from decimal import Decimal
import json

import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, LLMProvider, ModelConfig, SemanticCacheEntry, UsageRecord
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.services import semantic_cache_service
from app.services.exact_cache_service import build_exact_cache_key
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.provider_health_service import is_provider_healthy, mark_provider_unhealthy
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def _unit_vec() -> list[float]:
    vec = [0.0] * 768
    vec[0] = 1.0
    return vec


def _sqlite_similarity_statement(*, user_id, model, parameter_hash, now, **_kwargs):
    return (
        select(SemanticCacheEntry)
        .where(
            SemanticCacheEntry.user_id == user_id,
            SemanticCacheEntry.model == model,
            SemanticCacheEntry.parameter_hash == parameter_hash,
            SemanticCacheEntry.expires_at > now,
        )
        .limit(1)
    )


def _ok_chat_response(model: str, content: str) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": f"chatcmpl-{model}",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        },
    )


def _build_routing_app(
    sqlite_session_factory,
    *,
    handler,
    redis_client: FakeAsyncRedis | None = None,
    allow_cloud_fallback: bool = False,
    routing_enabled: bool = True,
    semantic_cache_enabled: bool = False,
):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
        openai_base_url="https://mock.openai.local/v1",
        ollama_base_url="http://mock.ollama.local/v1",
        ollama_models=["qwen2.5:3b"],
        routing_enabled=routing_enabled,
        routing_prefer_local=True,
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
        routing_allow_cloud_fallback=allow_cloud_fallback,
        semantic_cache_enabled=semantic_cache_enabled,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(
        redis_client if redis_client is not None else FakeAsyncRedis()  # type: ignore[arg-type]
    )
    return app


async def test_auto_selects_local_primary_and_preserves_telemetry(sqlite_session_factory) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return _ok_chat_response("qwen2.5:3b", "Local reply")

    app = _build_routing_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert resp.json()["model"] == "qwen2.5:3b"
    assert seen_urls == ["http://mock.ollama.local/v1/chat/completions"]

    async with sqlite_session_factory() as session:
        api_req = (await session.execute(select(APIRequest))).scalar_one()
        usage = (await session.execute(select(UsageRecord))).scalar_one()
        cost = (await session.execute(select(CostRecord))).scalar_one()
        assert api_req.model_requested == "auto"
        assert api_req.model_used == "qwen2.5:3b"
        assert usage.total_tokens == 150
        assert cost.actual_cost_usd == Decimal("0.00000000")


async def test_explicit_model_bypasses_auto_routing_even_with_cloud_fallback_enabled(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(status_code=503, json={"error": {"message": "down"}})

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        allow_cloud_fallback=True,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 502
    assert seen_urls == ["http://mock.ollama.local/v1/chat/completions"]


async def test_local_failure_with_cloud_fallback_disabled_never_calls_openai(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    fake_redis = FakeAsyncRedis()
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host or "")
        return httpx.Response(status_code=503, json={"error": {"message": "ollama down"}})

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        allow_cloud_fallback=False,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 502
    assert seen_hosts == ["mock.ollama.local"]
    assert await is_provider_healthy(app.state.redis_service, "ollama") is False

    async with sqlite_session_factory() as session:
        api_req = (await session.execute(select(APIRequest))).scalar_one()
        assert api_req.model_requested == "auto"
        assert api_req.model_used is None
        assert api_req.status_code == 502


@pytest.mark.parametrize("failure_mode", ["503", "429", "connect_timeout"])
async def test_local_failure_with_cloud_fallback_enabled_uses_one_eligible_cloud_fallback(
    sqlite_session_factory,
    failure_mode: str,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    fake_redis = FakeAsyncRedis()
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        calls.append((request.url.host or "", payload["model"]))
        if request.url.host == "mock.ollama.local":
            if failure_mode == "429":
                return httpx.Response(status_code=429, json={"error": "rate limit"})
            if failure_mode == "connect_timeout":
                raise httpx.ConnectTimeout("connect timed out", request=request)
            return httpx.Response(status_code=503, json={"error": "unavailable"})
        return _ok_chat_response("gpt-4o-mini", "Cloud fallback reply")

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        allow_cloud_fallback=True,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert resp.json()["model"] == "gpt-4o-mini"
    assert calls == [
        ("mock.ollama.local", "qwen2.5:3b"),
        ("mock.openai.local", "gpt-4o-mini"),
    ]
    assert await is_provider_healthy(app.state.redis_service, "ollama") is False
    assert await is_provider_healthy(app.state.redis_service, "openai") is True

    async with sqlite_session_factory() as session:
        api_req = (await session.execute(select(APIRequest))).scalar_one()
        cost = (await session.execute(select(CostRecord))).scalar_one()
        assert api_req.model_requested == "auto"
        assert api_req.model_used == "gpt-4o-mini"
        # 100 input * 0.15/1M + 50 output * 0.60/1M = 0.000015 + 0.000030 = 0.000045
        assert cost.actual_cost_usd == Decimal("0.00004500")


async def test_only_one_fallback_attempt_occurs_when_fallback_also_fails(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host or "")
        return httpx.Response(status_code=503, json={"error": "down"})

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        allow_cloud_fallback=True,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 502
    assert calls == ["mock.ollama.local", "mock.openai.local"]


@pytest.mark.parametrize("non_fallback_mode", ["read_timeout", "auth_401", "bad_request_400"])
async def test_non_retryable_errors_never_trigger_fallback(
    sqlite_session_factory,
    non_fallback_mode: str,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    fake_redis = FakeAsyncRedis()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host or "")
        if non_fallback_mode == "read_timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        if non_fallback_mode == "auth_401":
            return httpx.Response(status_code=401, json={"error": "unauthorized"})
        return httpx.Response(status_code=400, json={"error": "bad request"})

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        allow_cloud_fallback=True,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert calls == ["mock.ollama.local"]
    if non_fallback_mode == "bad_request_400":
        assert resp.status_code == 400
        assert await is_provider_healthy(app.state.redis_service, "ollama") is True
    else:
        assert resp.status_code in (502, 504)
        assert await is_provider_healthy(app.state.redis_service, "ollama") is False


async def test_successful_provider_response_clears_cooldown_and_redis_outage_does_not_crash(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    # 1. Explicit request succeeds and clears existing cooldown key
    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]
    await mark_provider_unhealthy(redis_svc, "ollama", 60)
    assert await is_provider_healthy(redis_svc, "ollama") is False

    def ok_handler(_: httpx.Request) -> httpx.Response:
        return _ok_chat_response("qwen2.5:3b", "Recovered")

    app = _build_routing_app(
        sqlite_session_factory,
        handler=ok_handler,
        redis_client=fake_redis,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert await is_provider_healthy(redis_svc, "ollama") is True

    # 2. Redis failure does not interrupt auto-routed chat
    failing_redis = FakeAsyncRedis(should_fail=True)
    app2 = _build_routing_app(
        sqlite_session_factory,
        handler=ok_handler,
        redis_client=failing_redis,
    )
    app2.state.settings = app2.state.settings.model_copy(update={"rate_limit_enabled": False})
    try:
        async with await create_test_client(app2) as client:
            resp2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app2.state.http_client.aclose()

    assert resp2.status_code == 200
    assert resp2.json()["model"] == "qwen2.5:3b"


async def test_exact_and_semantic_cache_consistency_with_auto_routing(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    monkeypatch.setattr(
        semantic_cache_service,
        "_build_similarity_statement",
        _sqlite_similarity_statement,
    )

    fake_redis = FakeAsyncRedis()
    chat_calls: list[tuple[str, str]] = []
    embed_calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if str(request.url).endswith("/embeddings"):
            embed_calls.append((request.url.host or "", payload["model"]))
            return httpx.Response(
                status_code=200,
                json={"data": [{"index": 0, "embedding": _unit_vec()}]},
            )
        chat_calls.append((request.url.host or "", payload["model"]))
        return _ok_chat_response("qwen2.5:3b", "Cached local answer")

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        semantic_cache_enabled=True,
    )
    try:
        async with await create_test_client(app) as client:
            # First auto request -> miss, calls ollama embed + ollama chat
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "auto",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            # Second identical auto request -> exact cache hit
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "auto",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            # Third auto request with slightly different prompt -> semantic cache hit via ollama embed
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "auto",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200
    assert chat_calls == [("mock.ollama.local", "qwen2.5:3b")]
    assert embed_calls == [
        ("mock.ollama.local", "nomic-embed-text"),
        ("mock.ollama.local", "nomic-embed-text"),
    ]

    async with sqlite_session_factory() as session:
        reqs = (
            await session.execute(select(APIRequest).order_by(APIRequest.created_at.asc()))
        ).scalars().all()
        assert len(reqs) == 3
        assert all(r.model_requested == "auto" for r in reqs)
        assert all(r.model_used == "qwen2.5:3b" for r in reqs)
        assert reqs[0].cache_hit is False
        assert reqs[1].cache_hit is True and reqs[1].cache_type == "exact"
        assert reqs[2].cache_hit is True and reqs[2].cache_type == "semantic"
        # Cache hits record zero upstream tokens and zero actual cost
        usages = (
            await session.execute(select(UsageRecord).order_by(UsageRecord.created_at.asc()))
        ).scalars().all()
        assert len(usages) == 3
        assert usages[0].total_tokens == 150
        assert usages[1].total_tokens == 0
        assert usages[2].total_tokens == 0


async def test_fallback_cache_safety_exact_key_and_no_semantic_store(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    user, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="fallback-cache@example.com"
    )

    monkeypatch.setattr(
        semantic_cache_service,
        "_build_similarity_statement",
        _sqlite_similarity_statement,
    )

    fake_redis = FakeAsyncRedis()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx.Response(
                status_code=200,
                json={"data": [{"index": 0, "embedding": _unit_vec()}]},
            )
        if request.url.host == "mock.ollama.local":
            return httpx.Response(status_code=503, json={"error": "ollama down"})
        return _ok_chat_response("gpt-4o-mini", "Fallback cached safely")

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        allow_cloud_fallback=True,
        semantic_cache_enabled=True,
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "auto",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert resp.json()["model"] == "gpt-4o-mini"

    primary_key = build_exact_cache_key(
        user.id,
        ChatCompletionRequest(
            model="qwen2.5:3b",
            temperature=0.0,
            messages=[ChatMessage(role="user", content="Hi")],
        ),
    )
    fallback_key = build_exact_cache_key(
        user.id,
        ChatCompletionRequest(
            model="gpt-4o-mini",
            temperature=0.0,
            messages=[ChatMessage(role="user", content="Hi")],
        ),
    )
    assert primary_key not in fake_redis._store
    assert fallback_key in fake_redis._store
    cached_payload = json.loads(fake_redis._store[fallback_key])
    assert cached_payload["model_name"] == "gpt-4o-mini"
    assert cached_payload["provider_name"] == "openai"

    async with sqlite_session_factory() as session:
        semantic_entries = (await session.execute(select(SemanticCacheEntry))).scalars().all()
        assert semantic_entries == []

        api_req = (await session.execute(select(APIRequest))).scalar_one()
        usage = (await session.execute(select(UsageRecord))).scalar_one()
        cost = (await session.execute(select(CostRecord))).scalar_one()
        assert api_req.model_requested == "auto"
        assert api_req.model_used == "gpt-4o-mini"
        assert usage.total_tokens == 150
        assert cost.actual_cost_usd == Decimal("0.00004500")


async def test_same_provider_fallback_is_skipped_in_favor_of_other_provider(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="skip-same-provider@example.com"
    )

    # Add a second cheap OpenAI model so candidates are:
    # 1. openai/gpt-4o-mini, 2. openai/gpt-4o-mini-alpha, 3. ollama/qwen2.5:3b, ...
    async with sqlite_session_factory() as session:
        openai_provider = (
            await session.execute(select(LLMProvider).where(LLMProvider.name == "openai"))
        ).scalar_one()
        session.add(
            ModelConfig(
                provider_id=openai_provider.id,
                model_name="gpt-4o-mini-alpha",
                tier="cheap",
                input_cost_per_1m=Decimal("0.150000"),
                output_cost_per_1m=Decimal("0.600000"),
                max_context_tokens=128000,
                is_active=True,
            )
        )
        await session.commit()

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        calls.append((request.url.host or "", payload["model"]))
        if request.url.host == "mock.openai.local":
            return httpx.Response(status_code=503, json={"error": "openai unavailable"})
        return _ok_chat_response("qwen2.5:3b", "Local cross-provider fallback")

    app = _build_routing_app(
        sqlite_session_factory,
        handler=handler,
        allow_cloud_fallback=False,
    )
    app.state.settings = app.state.settings.model_copy(
        update={"routing_prefer_local": False}
    )
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert resp.json()["model"] == "qwen2.5:3b"
    assert calls == [
        ("mock.openai.local", "gpt-4o-mini"),
        ("mock.ollama.local", "qwen2.5:3b"),
    ]
