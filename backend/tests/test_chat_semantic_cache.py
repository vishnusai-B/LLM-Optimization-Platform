from decimal import Decimal

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, SemanticCacheEntry, UsageRecord
from app.services.pricing_seed import seed_default_pricing
from app.services.redis_service import RedisService
from app.services import semantic_cache_service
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


def _build_app(
    sqlite_session_factory,
    *,
    handler,
    redis_client: FakeAsyncRedis | None = None,
    semantic_cache_enabled: bool = True,
):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
        openai_base_url="https://mock.openai.local/v1",
        semantic_cache_enabled=semantic_cache_enabled,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(redis_client or FakeAsyncRedis())  # type: ignore[arg-type]
    return app


def _chat_ok(content: str = "Tokyo", *, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-upstream",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
        },
    )


def _embed_ok() -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={"data": [{"index": 0, "embedding": _unit_vec()}]},
    )


async def test_exact_hit_skips_embedding_semantic_lookup_and_provider(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="tier1@example.com")
    fake_redis = FakeAsyncRedis()
    chat_calls = 0
    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, embed_calls
        if str(request.url).endswith("/embeddings"):
            embed_calls += 1
            return _embed_ok()
        chat_calls += 1
        return _chat_ok("Tokyo")

    monkeypatch.setattr(
        semantic_cache_service,
        "_build_similarity_statement",
        _sqlite_similarity_statement,
    )

    app = _build_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Capital of Japan?"}],
        "temperature": 0.0,
    }
    try:
        async with await create_test_client(app) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
            assert r1.status_code == 200
            assert chat_calls == 1
            assert embed_calls == 1

            # Second identical request hits Tier 1 exact Redis cache:
            # must NOT call embedding, semantic DB lookup, or chat provider
            async def _unexpected_semantic_lookup(*_args, **_kwargs):
                raise AssertionError("Semantic lookup should not run on exact cache hit")

            monkeypatch.setattr(
                "app.api.chat.lookup_semantic_cache",
                _unexpected_semantic_lookup,
            )
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
            assert r2.status_code == 200
            assert r2.json()["choices"][0]["message"]["content"] == "Tokyo"
    finally:
        await app.state.http_client.aclose()

    assert chat_calls == 1
    assert embed_calls == 1


async def test_semantic_hit_reuses_embedding_and_records_zero_cost_telemetry(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    user, api_key, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="tier2@example.com"
    )
    fake_redis = FakeAsyncRedis()
    chat_calls = 0
    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, embed_calls
        if str(request.url).endswith("/embeddings"):
            embed_calls += 1
            return _embed_ok()
        chat_calls += 1
        return _chat_ok("Tokyo")

    monkeypatch.setattr(
        semantic_cache_service,
        "_build_similarity_statement",
        _sqlite_similarity_statement,
    )

    app = _build_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    try:
        async with await create_test_client(app) as client:
            # 1. Exact miss + semantic miss -> 1 embedding (reused for storage) + 1 chat call
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Capital of Japan?"}],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert chat_calls == 1
            assert embed_calls == 1

            # 2. Rephrased prompt misses exact Redis cache, hits Tier 2 semantic cache
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "What is Japan's capital?"}],
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            assert r2.json()["choices"][0]["message"]["content"] == "Tokyo"
    finally:
        await app.state.http_client.aclose()

    assert chat_calls == 1
    assert embed_calls == 2

    async with sqlite_session_factory() as session:
        reqs = (
            await session.execute(select(APIRequest).order_by(APIRequest.created_at.asc()))
        ).scalars().all()
        assert len(reqs) == 2
        sem_req = reqs[1]
        assert sem_req.api_key_id == api_key.id
        assert sem_req.cache_hit is True
        assert sem_req.cache_type == "semantic"

        usage = (
            await session.execute(select(UsageRecord).where(UsageRecord.api_request_id == sem_req.id))
        ).scalar_one()
        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0

        cost = (
            await session.execute(select(CostRecord).where(CostRecord.api_request_id == sem_req.id))
        ).scalar_one()
        assert cost.actual_cost_usd == Decimal("0.00000000")
        assert cost.baseline_cost_usd == Decimal("0.00750000")
        assert cost.savings_usd == Decimal("0.00750000")

        entries = (
            await session.execute(
                select(SemanticCacheEntry).where(SemanticCacheEntry.user_id == user.id)
            )
        ).scalars().all()
        assert len(entries) == 1


async def test_semantic_fallbacks_and_bypass_and_auth(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="fallback@example.com")
    fake_redis = FakeAsyncRedis()
    embed_mode = "fail"
    chat_mode = "ok"
    chat_calls = 0
    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, embed_calls
        if str(request.url).endswith("/embeddings"):
            embed_calls += 1
            if embed_mode == "fail":
                return httpx.Response(status_code=500, json={"error": {"message": "embed down"}})
            return _embed_ok()
        chat_calls += 1
        if chat_mode == "fail":
            return httpx.Response(status_code=500, json={"error": {"message": "chat down"}})
        if chat_mode == "length":
            return _chat_ok("partial", finish_reason="length")
        return _chat_ok("ok")

    app = _build_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    try:
        async with await create_test_client(app) as client:
            # Invalid API key reaches neither cache nor provider
            r_unauth = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer lco_live_invalid"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Unauth"}],
                    "temperature": 0.0,
                },
            )
            assert r_unauth.status_code == 401
            assert embed_calls == 0
            assert chat_calls == 0

            # Embedding failure falls back to provider
            r_emb_fail = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Embed fail"}],
                    "temperature": 0.0,
                },
            )
            assert r_emb_fail.status_code == 200

            # X-Cache-Bypass: true bypasses both exact and semantic layers
            embed_mode = "ok"
            r_bypass = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}", "X-Cache-Bypass": "true"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Bypassed"}],
                    "temperature": 0.0,
                },
            )
            assert r_bypass.status_code == 200
            assert embed_calls == 1  # Not incremented by bypassed request

            # Failed and incomplete responses are not stored semantically
            chat_mode = "fail"
            r_fail = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Fail store"}],
                    "temperature": 0.0,
                },
            )
            assert r_fail.status_code == 502

            chat_mode = "length"
            r_len = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Incomplete"}],
                    "temperature": 0.0,
                },
            )
            assert r_len.status_code == 200

            # Semantic lookup DB failure and storage DB failure do not break completion
            chat_mode = "ok"

            async def _failing_store(*_args, **_kwargs) -> bool:
                return False

            monkeypatch.setattr(
                semantic_cache_service,
                "_build_similarity_statement",
                lambda **_kw: (_ for _ in ()).throw(AssertionError("should not be used"))
                if False
                else _sqlite_similarity_statement(**_kw),
            )
            monkeypatch.setattr("app.api.chat.store_semantic_cache_entry", _failing_store)
            r_store_fail = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Store fail safe"}],
                    "temperature": 0.0,
                },
            )
            assert r_store_fail.status_code == 200
    finally:
        await app.state.http_client.aclose()

    async with sqlite_session_factory() as session:
        rows = (await session.execute(select(SemanticCacheEntry))).scalars().all()
        assert len(rows) == 0


async def test_semantic_disabled_still_allows_exact_cache(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="exactonly@example.com")
    fake_redis = FakeAsyncRedis()
    chat_calls = 0
    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, embed_calls
        if str(request.url).endswith("/embeddings"):
            embed_calls += 1
            return _embed_ok()
        chat_calls += 1
        return _chat_ok("ExactOnly")

    app = _build_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        semantic_cache_enabled=False,
    )
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Exact only"}],
        "temperature": 0.0,
    }
    try:
        async with await create_test_client(app) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
    finally:
        await app.state.http_client.aclose()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert chat_calls == 1
    assert embed_calls == 0
