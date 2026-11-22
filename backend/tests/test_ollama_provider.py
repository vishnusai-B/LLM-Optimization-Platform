from decimal import Decimal
import json

import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, LLMProvider, ModelConfig, UsageRecord
from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnsupportedError,
    ProviderUpstreamError,
)
from app.providers.ollama_adapter import OllamaProviderAdapter
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


async def test_ollama_chat_completion_success_no_auth_header() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["has_auth"] = "authorization" in request.headers
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-ollama-1",
                "model": "qwen2.5:3b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "4"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 18,
                    "completion_tokens": 1,
                    "total_tokens": 19,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(
            http_client=client,
            base_url="http://host.docker.internal:11434/v1",
            timeout_seconds=60.0,
        )
        req_payload = {
            "model": "qwen2.5:3b",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "temperature": 0.0,
        }
        result = await adapter.chat_completion(req_payload)

    assert captured["url"] == "http://host.docker.internal:11434/v1/chat/completions"
    assert captured["has_auth"] is False
    assert captured["payload"] == req_payload

    assert result.provider_name == "ollama"
    assert result.model_name == "qwen2.5:3b"
    assert result.content == "4"
    assert result.finish_reason == "stop"
    assert result.input_tokens == 18
    assert result.output_tokens == 1
    assert result.total_tokens == 19


async def test_ollama_streaming_rejected() -> None:
    async with httpx.AsyncClient() as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUnsupportedError):
            await adapter.chat_completion(
                {
                    "model": "qwen2.5:3b",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                }
            )


async def test_ollama_http_error_handling() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=500, json={"error": "model failed"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUpstreamError) as exc_info:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert exc_info.value.retryable is True
    assert exc_info.value.affects_health is True
    assert "model failed" not in str(exc_info.value)


@pytest.mark.parametrize("status_code", [400, 404, 422])
async def test_ollama_bad_request_errors_do_not_degrade_health(status_code: int) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            json={"error": "sensitive-ollama-validation-detail"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderBadRequestError) as exc_info:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert exc_info.value.affects_health is False
    assert "sensitive-ollama-validation-detail" not in str(exc_info.value)


async def test_ollama_rate_limit_and_auth_error_flags() -> None:
    def rate_limit_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": "too many requests"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(rate_limit_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderRateLimitError) as rl_exc:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert rl_exc.value.retryable is True
    assert rl_exc.value.affects_health is True

    def auth_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=403, json={"error": "forbidden"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(auth_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderAuthError) as auth_exc:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert auth_exc.value.retryable is False
    assert auth_exc.value.affects_health is True


async def test_ollama_timeout_and_connection_errors() -> None:
    def connect_timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_timeout_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderTimeoutError) as ct_exc:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert ct_exc.value.retryable is True
    assert ct_exc.value.affects_health is True

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderTimeoutError) as rt_exc:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert rt_exc.value.retryable is False
    assert rt_exc.value.affects_health is True

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUpstreamError) as conn_exc:
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert conn_exc.value.retryable is True
    assert conn_exc.value.affects_health is True


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(status_code=200, content=b"not-json"),
        httpx.Response(status_code=200, json=["unexpected-list"]),
    ],
)
async def test_ollama_malformed_response_handling(response: httpx.Response) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUpstreamError):
            await adapter.chat_completion(
                {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]}
            )


async def test_ollama_embedding_success_and_no_auth_header() -> None:
    captured: dict[str, object] = {}
    expected_vec = [0.02] * 768

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["has_auth"] = "authorization" in request.headers
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={"data": [{"index": 0, "embedding": expected_vec}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(
            http_client=client,
            base_url="http://host.docker.internal:11434/v1",
        )
        vec = await adapter.create_embedding(
            text="Capital of Japan?",
            model="nomic-embed-text",
            dimensions=768,
        )

    assert captured["url"] == "http://host.docker.internal:11434/v1/embeddings"
    assert captured["has_auth"] is False
    assert captured["payload"] == {
        "input": "Capital of Japan?",
        "model": "nomic-embed-text",
    }
    assert len(vec) == 768
    assert vec == expected_vec


@pytest.mark.parametrize(
    "response_body",
    [
        {},
        {"data": []},
        {"data": [{}]},
        {"data": [{"embedding": [0.1] * 767}]},
        {"data": [{"embedding": [0.1] * 769}]},
        {"data": [{"embedding": ["bad"] * 768}]},
        {"data": [{"embedding": [True] * 768}]},
        {"data": [{"embedding": [float("nan")] + [0.1] * 767}]},
        {"data": [{"embedding": [float("inf")] + [0.1] * 767}]},
    ],
)
async def test_ollama_embedding_rejects_malformed_or_wrong_dimensions(
    response_body: dict[str, object],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            content=json.dumps(response_body, allow_nan=True).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUpstreamError):
            await adapter.create_embedding(
                text="Hello",
                model="nomic-embed-text",
                dimensions=768,
            )


async def test_ollama_embedding_rejects_non_768_requested_dimension() -> None:
    async with httpx.AsyncClient() as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUnsupportedError):
            await adapter.create_embedding(
                text="Hello",
                model="nomic-embed-text",
                dimensions=1536,
            )


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, ProviderAuthError),
        (429, ProviderRateLimitError),
        (500, ProviderUpstreamError),
    ],
)
async def test_ollama_embedding_http_errors(
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=status_code, json={"error": "err"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(expected_exc):
            await adapter.create_embedding(
                text="Hello",
                model="nomic-embed-text",
                dimensions=768,
            )


async def test_ollama_embedding_timeout_and_connection_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderTimeoutError):
            await adapter.create_embedding(text="Hello", model="nomic-embed-text")

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_handler)) as client:
        adapter = OllamaProviderAdapter(http_client=client)
        with pytest.raises(ProviderUpstreamError):
            await adapter.create_embedding(text="Hello", model="nomic-embed-text")


async def test_seed_default_pricing_is_idempotent_with_ollama_and_openai(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(
        sqlite_session_factory,
        openai_base_url="https://api.openai.com/v1",
    )
    await seed_ollama_pricing(
        sqlite_session_factory,
        ollama_base_url="http://host.docker.internal:11434/v1",
    )
    await seed_default_pricing(
        sqlite_session_factory,
        openai_base_url="https://api.openai.com/v1",
    )
    await seed_ollama_pricing(
        sqlite_session_factory,
        ollama_base_url="http://host.docker.internal:11434/v1",
    )

    async with sqlite_session_factory() as session:
        providers = (await session.execute(select(LLMProvider))).scalars().all()
        assert {p.name for p in providers} == {"openai", "ollama"}

        ollama_provider = next(p for p in providers if p.name == "ollama")
        assert ollama_provider.provider_type == "ollama"

        ollama_models = (
            await session.execute(
                select(ModelConfig).where(ModelConfig.provider_id == ollama_provider.id)
            )
        ).scalars().all()
        assert len(ollama_models) == 1
        assert ollama_models[0].model_name == "qwen2.5:3b"
        assert ollama_models[0].tier == "local"
        assert ollama_models[0].input_cost_per_1m == Decimal("0")
        assert ollama_models[0].output_cost_per_1m == Decimal("0")


async def test_chat_routing_ollama_and_openai_with_telemetry_and_cache(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="ollama-route@example.com"
    )
    fake_redis = FakeAsyncRedis()
    requests_seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((str(request.url), request.headers.get("authorization")))
        if str(request.url).startswith("http://mock.ollama.local"):
            if str(request.url).endswith("/embeddings"):
                return httpx.Response(status_code=500, json={"error": "embed skipped"})
            return httpx.Response(
                status_code=200,
                json={
                    "id": "chatcmpl-ollama",
                    "model": "qwen2.5:3b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Local ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 4,
                        "total_tokens": 16,
                    },
                },
            )
        if str(request.url).endswith("/embeddings"):
            raise AssertionError("OpenAI embeddings must not be called for Ollama")
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-openai",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Cloud ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    # First test Ollama routing with openai_api_key=None
    settings_no_openai = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_api_key=None,
        openai_base_url="https://mock.openai.local/v1",
        ollama_base_url="http://mock.ollama.local/v1",
        ollama_models=["qwen2.5:3b"],
    )
    app = create_app(settings_no_openai)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    try:
        async with await create_test_client(app) as client:
            r_ollama = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "qwen2.5:3b",
                    "messages": [{"role": "user", "content": "Hi local"}],
                    "temperature": 0.0,
                },
            )
            assert r_ollama.status_code == 200
            assert r_ollama.json()["choices"][0]["message"]["content"] == "Local ok"

            # Second identical request hits exact Redis cache
            r_ollama_cached = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "qwen2.5:3b",
                    "messages": [{"role": "user", "content": "Hi local"}],
                    "temperature": 0.0,
                },
            )
            assert r_ollama_cached.status_code == 200
            assert len(requests_seen) == 2
            assert requests_seen[0] == (
                "http://mock.ollama.local/v1/embeddings",
                None,
            )
            assert requests_seen[1] == (
                "http://mock.ollama.local/v1/chat/completions",
                None,
            )

            # OpenAI model still selects OpenAI (and fails with 503 when openai_api_key=None)
            r_openai_no_key = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi cloud"}],
                    "temperature": 0.2,
                },
            )
            assert r_openai_no_key.status_code == 503

            # With OpenAI key configured, OpenAI model routes to OpenAI with Bearer header
            app.state.settings = Settings(
                app_env="development",
                database_url="sqlite+aiosqlite:///:memory:",
                redis_url="redis://localhost:6379/0",
                openai_enabled=True,
                openai_api_key=SecretStr("sk-test-cloud"),
                openai_base_url="https://mock.openai.local/v1",
                ollama_base_url="http://mock.ollama.local/v1",
                ollama_models=["qwen2.5:3b"],
            )
            r_openai_ok = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi cloud"}],
                    "temperature": 0.2,
                },
            )
            assert r_openai_ok.status_code == 200
            assert requests_seen[-1] == (
                "https://mock.openai.local/v1/chat/completions",
                "Bearer sk-test-cloud",
            )
    finally:
        await app.state.http_client.aclose()

    async with sqlite_session_factory() as session:
        reqs = (
            await session.execute(select(APIRequest).order_by(APIRequest.created_at.asc()))
        ).scalars().all()
        ollama_miss = reqs[0]
        assert ollama_miss.model_used == "qwen2.5:3b"
        assert ollama_miss.cache_hit is False

        usage = (
            await session.execute(
                select(UsageRecord).where(UsageRecord.api_request_id == ollama_miss.id)
            )
        ).scalar_one()
        assert usage.input_tokens == 12
        assert usage.output_tokens == 4
        assert usage.total_tokens == 16

        cost = (
            await session.execute(
                select(CostRecord).where(CostRecord.api_request_id == ollama_miss.id)
            )
        ).scalar_one()
        assert cost.actual_cost_usd == Decimal("0")
        assert cost.baseline_cost_usd == Decimal("0.00007000")
        assert cost.savings_usd == Decimal("0.00007000")

