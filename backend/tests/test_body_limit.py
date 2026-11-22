from collections.abc import AsyncIterator
import json

import httpx
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app
from tests.conftest import create_test_client, seed_test_api_key


def _build_limited_app(max_bytes: int = 1024):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-limit-test",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
        max_request_body_bytes=max_bytes,
    )
    app = create_app(settings)
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return app


async def test_request_below_size_limit_succeeds(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    app = _build_limited_app(max_bytes=2048)
    app.state.session_factory = sqlite_session_factory
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200


async def test_oversized_request_with_content_length_returns_413() -> None:
    app = _build_limited_app(max_bytes=1024)
    oversized_payload = json.dumps(
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "x" * 2048}],
        }
    ).encode("utf-8")

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                content=oversized_payload,
                headers={"Content-Type": "application/json"},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 413
    body = resp.json()
    assert body["error"]["code"] == 413
    assert "maximum allowed size" in body["error"]["message"]


async def test_oversized_chunked_request_without_content_length_returns_413() -> None:
    app = _build_limited_app(max_bytes=1024)

    async def chunked_body() -> AsyncIterator[bytes]:
        yield b'{"model":"gpt-4o-mini","messages":[{"role":"user","content":"'
        for _ in range(10):
            yield b"a" * 256
        yield b'"}]}'

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                content=chunked_body(),
                headers={"Content-Type": "application/json"},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 413
    body = resp.json()
    assert body["error"]["code"] == 413
    assert "maximum allowed size" in body["error"]["message"]
