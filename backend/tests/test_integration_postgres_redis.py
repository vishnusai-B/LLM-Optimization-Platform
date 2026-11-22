import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import math
import os
import uuid

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
import pytest
from sqlalchemy import delete, select, text

from app.core.config import Settings
from app.database.session import create_engine_and_sessionmaker
from app.main import create_app
from app.models import APIKey, APIRequest, CostRecord, SemanticCacheEntry, UsageRecord, User
from app.providers.base import BaseProviderAdapter, ProviderCompletionResponse
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.services import request_logger as request_logger_mod
from app.services.api_key_service import create_user_api_key
from app.services.auth_service import hash_password
from app.services.pricing_seed import seed_default_pricing
from app.services.quota_service import (
    _sum_spend_micros,
    acquire_quota_reservation,
    release_quota_reservation,
    utc_daily_bounds,
    utc_monthly_bounds,
)
from app.services.redis_service import RedisService
from app.services.semantic_cache_service import (
    lookup_semantic_cache,
    store_semantic_cache_entry,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="Set RUN_INTEGRATION_TESTS=1 with live PostgreSQL and Redis to run integration tests",
)


@pytest.mark.integration
async def test_real_postgres_pgvector_and_redis_readiness() -> None:
    settings = Settings()
    engine, session_factory = create_engine_and_sessionmaker(settings)
    redis_svc = RedisService(settings.redis_url)

    try:
        async with session_factory() as session:
            ext = (
                await session.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                )
            ).scalar_one_or_none()
            assert ext == "vector"

        assert await redis_svc.set("integration:test", "ok", ttl_seconds=10) is True
        assert await redis_svc.get("integration:test") == "ok"
        assert await redis_svc.delete("integration:test") is True

        app = create_app(settings)
        app.state.session_factory = session_factory
        app.state.redis_service = redis_svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/ready")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ready", "postgres": "ok", "redis": "ok"}
    finally:
        await redis_svc.close()
        await engine.dispose()


@pytest.mark.integration
async def test_real_pgvector_semantic_cache_lookup_and_isolation() -> None:
    settings = Settings(semantic_cache_similarity_threshold=0.92)
    engine, session_factory = create_engine_and_sessionmaker(settings)
    base_vec = [0.0] * 768
    base_vec[0] = 1.0

    near_vec = [0.0] * 768
    near_vec[0] = 0.99
    near_vec[1] = math.sqrt(1.0 - 0.99**2)

    class _IntegrationStubAdapter(BaseProviderAdapter):
        provider_name = "openai"

        async def chat_completion(self, payload: dict[str, object]) -> ProviderCompletionResponse:
            raise NotImplementedError

        async def create_embedding(
            self,
            *,
            text: str,
            model: str,
            dimensions: int | None = None,
        ) -> list[float]:
            return near_vec

    user_a = User(
        email=f"pgvec-a-{uuid.uuid4().hex[:8]}@example.com",
        password_hash=hash_password("TestPass123!"),
    )
    user_b = User(
        email=f"pgvec-b-{uuid.uuid4().hex[:8]}@example.com",
        password_hash=hash_password("TestPass123!"),
    )

    try:
        async with session_factory() as session:
            session.add_all([user_a, user_b])
            await session.commit()
            await session.refresh(user_a)
            await session.refresh(user_b)

        req = ChatCompletionRequest(
            model="gpt-4o-mini",
            messages=[ChatMessage(role="user", content="Capital of Japan?")],
            temperature=0.0,
        )
        stored = await store_semantic_cache_entry(
            session_factory,
            user_id=user_a.id,
            body=req,
            result=ProviderCompletionResponse(
                provider_name="openai",
                model_name="gpt-4o-mini",
                content="Tokyo",
                input_tokens=10,
                output_tokens=2,
                total_tokens=12,
                finish_reason="stop",
            ),
            embedding=base_vec,
            settings=settings,
        )
        assert stored is True

        adapter = _IntegrationStubAdapter()
        hit_a = await lookup_semantic_cache(
            session_factory,
            user_id=user_a.id,
            body=req,
            adapter=adapter,
            settings=settings,
        )
        assert hit_a.hit is not None
        assert hit_a.hit.content == "Tokyo"

        hit_b = await lookup_semantic_cache(
            session_factory,
            user_id=user_b.id,
            body=req,
            adapter=adapter,
            settings=settings,
        )
        assert hit_b.hit is None
    finally:
        async with session_factory() as session:
            await session.execute(
                delete(SemanticCacheEntry).where(
                    SemanticCacheEntry.user_id.in_([user_a.id, user_b.id])
                )
            )
            await session.execute(delete(User).where(User.id.in_([user_a.id, user_b.id])))
            await session.commit()
        await engine.dispose()


@pytest.mark.integration
async def test_real_redis_lua_quota_lock_reserve_renew_expiry_and_release() -> None:
    settings = Settings()
    redis_svc = RedisService(settings.redis_url)
    tag = uuid.uuid4().hex[:12]
    lock_key = f"lco:quota:v1:lock:inttest:{tag}"
    amt_u = f"lco:quota:v1:amt:inttest:u:{tag}"
    exp_u = f"lco:quota:v1:exp:inttest:u:{tag}"
    amt_k = f"lco:quota:v1:amt:inttest:k:{tag}"
    exp_k = f"lco:quota:v1:exp:inttest:k:{tag}"
    scope_keys = [amt_u, exp_u, amt_k, exp_k]

    try:
        # 1. Lock ownership, renewal, and release on real Redis
        assert await redis_svc.acquire_lock(lock_key, "tok-1", 5000) is True
        assert await redis_svc.acquire_lock(lock_key, "tok-2", 5000) is False
        assert await redis_svc.renew_lock(lock_key, "tok-2", 5000) is False
        assert await redis_svc.renew_lock(lock_key, "tok-1", 5000) is True
        assert await redis_svc.release_lock(lock_key, "tok-2") is False
        assert await redis_svc.release_lock(lock_key, "tok-1") is True

        # 2. Atomic multi-scope reserve: if scope 2 fails, scope 1 is NOT mutated
        assert (
            await redis_svc.reserve_quota(
                scope_keys=scope_keys,
                reservation_id="res-reject",
                est_micros=600,
                now_ms=1000,
                expires_at_ms=5000,
                key_ttl_seconds=60,
                committed_and_limits=[0, 1000, 0, 500],
            )
            is False
        )
        assert await redis_svc._client.hlen(amt_u) == 0

        # 3. Valid multi-scope reserve + lease renewal
        assert (
            await redis_svc.reserve_quota(
                scope_keys=scope_keys,
                reservation_id="res-1",
                est_micros=400,
                now_ms=1000,
                expires_at_ms=2000,
                key_ttl_seconds=60,
                committed_and_limits=[0, 1000, 0, 500],
            )
            is True
        )
        assert (
            await redis_svc.renew_quota_lease(
                scope_keys=scope_keys,
                reservation_id="res-1",
                new_expires_at_ms=8000,
                key_ttl_seconds=60,
            )
            is True
        )
        assert await redis_svc._client.zscore(exp_u, "res-1") == 8000.0

        # 4. Expired reservation cleanup in real Redis Lua
        assert (
            await redis_svc.reserve_quota(
                scope_keys=scope_keys,
                reservation_id="res-2",
                est_micros=200,
                now_ms=9000,
                expires_at_ms=15000,
                key_ttl_seconds=60,
                committed_and_limits=[0, 1000, 0, 500],
            )
            is True
        )
        assert await redis_svc._client.hexists(amt_u, "res-1") == 0
        assert await redis_svc._client.hexists(amt_u, "res-2") == 1

        # 5. Idempotent release
        assert await redis_svc.release_quota(scope_keys=scope_keys, reservation_id="res-2") is True
        assert await redis_svc.release_quota(scope_keys=scope_keys, reservation_id="res-2") is True
        assert await redis_svc._client.hlen(amt_u) == 0
        assert await redis_svc._client.hlen(amt_k) == 0
        assert (
            await redis_svc.renew_quota_lease(
                scope_keys=scope_keys,
                reservation_id="res-2",
                new_expires_at_ms=20000,
                key_ttl_seconds=60,
            )
            is False
        )
    finally:
        await redis_svc._client.delete(lock_key, *scope_keys)
        await redis_svc.close()


@pytest.mark.integration
async def test_real_postgres_daily_monthly_spend_and_concurrent_quota_coordination() -> None:
    settings = Settings(
        quota_daily_usd_per_user=Decimal("0.00650000"),
        quota_monthly_usd_per_user=Decimal("0.02000000"),
        quota_default_estimated_output_tokens=100,
    )
    engine, session_factory = create_engine_and_sessionmaker(settings)
    redis_svc = RedisService(settings.redis_url)
    await seed_default_pricing(session_factory, openai_base_url=settings.openai_base_url)

    user = User(
        email=f"quota-int-{uuid.uuid4().hex[:8]}@example.com",
        password_hash=hash_password("TestPass123!"),
    )
    api_key_id: uuid.UUID | None = None
    now = datetime.now(timezone.utc)
    day_label = now.strftime("%Y-%m-%d")
    month_label = now.strftime("%Y-%m")

    try:
        async with session_factory() as session:
            session.add(user)
            await session.commit()
            await session.refresh(user)
            api_key, _ = await create_user_api_key(
                session, user_id=user.id, name="quota-int-key"
            )
            api_key_id = api_key.id

            # 1. Current day/month committed spend ($0.0050)
            req_today = APIRequest(
                request_id=f"req_int_{uuid.uuid4().hex[:12]}",
                api_key_id=api_key.id,
                model_requested="gpt-4o",
                model_used="gpt-4o",
                status_code=200,
                latency_ms=10,
                cache_hit=False,
                created_at=now,
            )
            # 2. Cache hit ($0.0000)
            req_cache = APIRequest(
                request_id=f"req_int_{uuid.uuid4().hex[:12]}",
                api_key_id=api_key.id,
                model_requested="gpt-4o",
                model_used="gpt-4o",
                status_code=200,
                latency_ms=2,
                cache_hit=True,
                cache_type="exact",
                created_at=now,
            )
            # 3. Previous month spend ($0.0500) -> excluded from current day & current month
            prev_month_dt = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
            req_prev = APIRequest(
                request_id=f"req_int_{uuid.uuid4().hex[:12]}",
                api_key_id=api_key.id,
                model_requested="gpt-4o",
                model_used="gpt-4o",
                status_code=200,
                latency_ms=10,
                cache_hit=False,
                created_at=prev_month_dt,
            )
            session.add_all([req_today, req_cache, req_prev])
            await session.flush()
            session.add_all(
                [
                    CostRecord(
                        api_request_id=req_today.id,
                        actual_cost_usd=Decimal("0.00500000"),
                        currency="USD",
                    ),
                    CostRecord(
                        api_request_id=req_cache.id,
                        actual_cost_usd=Decimal("0.00000000"),
                        currency="USD",
                    ),
                    CostRecord(
                        api_request_id=req_prev.id,
                        actual_cost_usd=Decimal("0.05000000"),
                        currency="USD",
                    ),
                ]
            )
            await session.commit()

            d_start, d_end = utc_daily_bounds(now)
            m_start, m_end = utc_monthly_bounds(now)
            assert (
                await _sum_spend_micros(
                    session, start_dt=d_start, end_dt=d_end, user_id=user.id
                )
                == 500_000
            )
            assert (
                await _sum_spend_micros(
                    session, start_dt=m_start, end_dt=m_end, user_id=user.id
                )
                == 500_000
            )

        # Remaining daily budget is $0.0015 (~$0.0010025 per gpt-4o call) -> max 1 of 4 concurrent callers succeeds
        req_body = ChatCompletionRequest(
            model="gpt-4o",
            messages=[ChatMessage(role="user", content="Hello")],
        )
        results = await asyncio.gather(
            *[
                acquire_quota_reservation(
                    session_factory,
                    redis_svc,
                    user_id=user.id,
                    api_key_id=api_key_id,
                    body=req_body,
                    candidates=[("openai", "gpt-4o")],
                    settings=settings,
                )
                for _ in range(4)
            ],
            return_exceptions=True,
        )
        granted = [r for r in results if not isinstance(r, Exception)]
        rejected = [r for r in results if isinstance(r, Exception)]
        assert len(granted) == 1
        assert len(rejected) == 3
        assert all(getattr(e, "status_code", None) == 429 for e in rejected)
        await release_quota_reservation(granted[0], redis_svc)
    finally:
        await redis_svc._client.delete(
            f"lco:quota:v1:lock:user:{user.id}",
            f"lco:quota:v1:amt:user:{user.id}:daily:{day_label}",
            f"lco:quota:v1:exp:user:{user.id}:daily:{day_label}",
            f"lco:quota:v1:amt:user:{user.id}:monthly:{month_label}",
            f"lco:quota:v1:exp:user:{user.id}:monthly:{month_label}",
        )
        async with session_factory() as session:
            if api_key_id is not None:
                req_ids = (
                    await session.execute(
                        select(APIRequest.id).where(APIRequest.api_key_id == api_key_id)
                    )
                ).scalars().all()
                if req_ids:
                    await session.execute(
                        delete(CostRecord).where(CostRecord.api_request_id.in_(req_ids))
                    )
                    await session.execute(
                        delete(UsageRecord).where(UsageRecord.api_request_id.in_(req_ids))
                    )
                    await session.execute(
                        delete(APIRequest).where(APIRequest.id.in_(req_ids))
                    )
                await session.execute(delete(APIKey).where(APIKey.id == api_key_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()
        await redis_svc.close()
        await engine.dispose()


@pytest.mark.integration
async def test_real_postgres_redis_quota_commit_before_release_end_to_end(
    monkeypatch,
) -> None:
    import httpx

    settings = Settings(
        app_env="development",
        openai_api_key=SecretStr("sk-int-test"),
        openai_base_url="https://mock.openai.local/v1",
        quota_enabled=True,
        quota_daily_usd_per_user=Decimal("0.50000000"),
        quota_default_estimated_output_tokens=100,
    )
    engine, session_factory = create_engine_and_sessionmaker(settings)
    redis_svc = RedisService(settings.redis_url)
    await seed_default_pricing(session_factory, openai_base_url=settings.openai_base_url)

    user = User(
        email=f"quota-e2e-{uuid.uuid4().hex[:8]}@example.com",
        password_hash=hash_password("TestPass123!"),
    )
    api_key_id: uuid.UUID | None = None
    now = datetime.now(timezone.utc)
    day_label = now.strftime("%Y-%m-%d")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-int",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            },
        )

    observed_reserved_during_commit: list[int] = []
    orig_record = request_logger_mod.record_successful_completion

    async def _spy_record(*args, **kwargs):
        amt_key = f"lco:quota:v1:amt:user:{user.id}:daily:{day_label}"
        observed_reserved_during_commit.append(await redis_svc._client.hlen(amt_key))
        return await orig_record(*args, **kwargs)

    monkeypatch.setattr("app.api.chat.record_successful_completion", _spy_record)

    app = create_app(settings)
    app.state.session_factory = session_factory
    app.state.redis_service = redis_svc
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        async with session_factory() as session:
            session.add(user)
            await session.commit()
            await session.refresh(user)
            api_key, raw_key = await create_user_api_key(
                session, user_id=user.id, name="quota-e2e-key"
            )
            api_key_id = api_key.id

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
            )
        assert resp.status_code == 200
        # Reservation was still active in real Redis while CostRecord was being committed
        assert observed_reserved_during_commit == [1]
        # Reservation is released after completion + DB commit
        amt_key = f"lco:quota:v1:amt:user:{user.id}:daily:{day_label}"
        assert await redis_svc._client.hlen(amt_key) == 0

        async with session_factory() as session:
            cost = (
                await session.execute(
                    select(CostRecord)
                    .join(APIRequest, CostRecord.api_request_id == APIRequest.id)
                    .where(APIRequest.api_key_id == api_key_id)
                )
            ).scalar_one()
            assert cost.actual_cost_usd == Decimal("0.00004500")
    finally:
        await app.state.http_client.aclose()
        await redis_svc._client.delete(
            f"lco:quota:v1:lock:user:{user.id}",
            f"lco:quota:v1:amt:user:{user.id}:daily:{day_label}",
            f"lco:quota:v1:exp:user:{user.id}:daily:{day_label}",
        )
        async with session_factory() as session:
            if api_key_id is not None:
                req_ids = (
                    await session.execute(
                        select(APIRequest.id).where(APIRequest.api_key_id == api_key_id)
                    )
                ).scalars().all()
                if req_ids:
                    await session.execute(
                        delete(CostRecord).where(CostRecord.api_request_id.in_(req_ids))
                    )
                    await session.execute(
                        delete(UsageRecord).where(UsageRecord.api_request_id.in_(req_ids))
                    )
                    await session.execute(
                        delete(APIRequest).where(APIRequest.id.in_(req_ids))
                    )
                await session.execute(delete(APIKey).where(APIKey.id == api_key_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()
        await redis_svc.close()
        await engine.dispose()
