import httpx
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.main import create_app
from tests.conftest import create_test_client, seed_test_api_key


def _build_chat_app(
    sqlite_session_factory,
    *,
    handler,
    api_key: str | None = "sk-test-secret",
    app_env: str = "development",
):
    settings = Settings(
        app_env=app_env,
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr(api_key) if api_key is not None else None,
        openai_base_url="https://mock.openai.local/v1",
        jwt_secret_key=(
            SecretStr("prod-test-jwt-secret-key-at-least-32-chars")
            if app_env == "production"
            else None
        ),
        cors_origins=(
            ["https://app.example.com"]
            if app_env == "production"
            else ["http://localhost:5173", "http://localhost:3000"]
        ),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return app


async def test_chat_completion_success(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-upstream",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Tokyo"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 2,
                    "total_tokens": 13,
                },
            },
        )

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Capital of Japan?"}],
                    "temperature": 0.2,
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "gpt-4o-mini"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Tokyo"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 2,
        "total_tokens": 13,
    }


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"model": "gpt-4o-mini", "messages": []},
        {"model": "", "messages": [{"role": "user", "content": "Hi"}]},
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "   "}]},
        {"model": "gpt-4o-mini", "messages": [{"role": "invalid_role", "content": "Hi"}]},
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 0,
        },
    ],
)
async def test_chat_completion_validation_errors(
    sqlite_session_factory, bad_payload: dict
) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Upstream should not be called on invalid payload")

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=bad_payload,
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == 422
    assert isinstance(body["error"]["details"], list)
    assert all("input" not in item for item in body["error"]["details"])


async def test_chat_completion_streaming_rejected(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Upstream should not be called for streaming")

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "provider_unsupported"


async def test_chat_completion_missing_api_key(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Upstream should not be called when API key is missing")

    app = _build_chat_app(sqlite_session_factory, handler=handler, api_key=None)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "provider_not_configured"


async def test_chat_completion_provider_401_hides_secret_and_raw_body(
    sqlite_session_factory,
) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=401,
            json={"error": {"message": "Invalid key sk-test-secret from upstream"}},
        )

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "provider_auth_error"
    assert "sk-test-secret" not in resp.text
    assert "from upstream" not in resp.text


async def test_chat_completion_provider_429(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": {"message": "Rate limit"}})

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "provider_rate_limited"


async def test_chat_completion_provider_timeout(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "provider_timeout"


async def test_chat_completion_provider_500_sanitized(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=500, text="Raw internal upstream traceback")

    app = _build_chat_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "provider_upstream_error"
    assert "Raw internal" not in resp.text


async def test_chat_completion_in_production_enforces_auth_quota_rate_limit_and_ollama_default(
    sqlite_session_factory,
) -> None:
    from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
    from app.services.redis_service import RedisService
    from tests.conftest import FakeAsyncRedis

    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    def handler(request: httpx.Request) -> httpx.Response:
        if "mock.openai.local" in str(request.url):
            raise AssertionError("OpenAI must stay disabled by default in production")
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-prod-ollama",
                "model": "qwen2.5:3b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Prod local reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    settings = Settings(
        app_env="production",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("prod-test-jwt-secret-key-at-least-32-chars"),
        cors_origins=["https://app.example.com"],
        ollama_base_url="http://mock.ollama.local/v1",
        ollama_models=["qwen2.5:3b"],
        rate_limit_chat_per_api_key_per_minute=2,
        quota_enabled=True,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]

    try:
        async with await create_test_client(app) as client:
            # 1. Missing auth and invalid API key rejected in production
            r_unauth = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_unauth.status_code == 401

            r_bad_key = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer lco_live_invalid_key"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_bad_key.status_code == 401

            # 2. Valid authenticated production request succeeds via Ollama
            r_ok1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_ok1.status_code == 200
            assert r_ok1.json()["choices"][0]["message"]["content"] == "Prod local reply"

            r_ok2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi again"}]},
            )
            assert r_ok2.status_code == 200

            # 3. Rate limit remains active in production
            r_limited = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Third"}]},
            )
            assert r_limited.status_code == 429

            # 4. Explicit OpenAI model remains disabled by default in production
            app.state.redis_service = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]
            r_openai = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_openai.status_code == 503
    finally:
        await app.state.http_client.aclose()
