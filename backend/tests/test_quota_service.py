import asyncio
from decimal import Decimal

import httpx
from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord
from app.services import quota_service, semantic_cache_service
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.quota_service import (
    acquire_quota_reservation,
    release_quota_reservation,
    run_with_quota_lease,
    usd_to_micros,
)
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def _ok_chat_response(model: str = "gpt-4o", *, prompt_tokens: int = 100, completion_tokens: int = 50) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": f"chatcmpl-{model}",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def _build_quota_app(
    sqlite_session_factory,
    *,
    handler,
    redis_client: FakeAsyncRedis | None = None,
    daily_user: Decimal | None = None,
    monthly_user: Decimal | None = None,
    daily_key: Decimal | None = None,
    lease_seconds: int = 60,
    allow_cloud_fallback: bool = False,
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
        routing_allow_cloud_fallback=allow_cloud_fallback,
        semantic_cache_enabled=semantic_cache_enabled,
        quota_enabled=True,
        quota_daily_usd_per_user=daily_user,
        quota_monthly_usd_per_user=monthly_user,
        quota_daily_usd_per_api_key=daily_key,
        quota_lease_seconds=lease_seconds,
        quota_default_estimated_output_tokens=100,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(
        redis_client if redis_client is not None else FakeAsyncRedis()  # type: ignore[arg-type]
    )
    return app


def test_quota_settings_defaults_and_safe_lua_precision() -> None:
    defaults = Settings()
    assert defaults.quota_enabled is True
    assert defaults.quota_daily_usd_per_user is None
    assert defaults.quota_monthly_usd_per_user is None
    assert defaults.quota_daily_usd_per_api_key is None
    assert defaults.quota_lease_seconds == 60

    with pytest.raises(ValidationError):
        Settings(quota_daily_usd_per_user=Decimal("200000000"))

    with pytest.raises(ValueError, match="safe Lua integer"):
        usd_to_micros(Decimal("100000000"))


async def test_concurrent_reservations_enforce_cap_and_duplicate_release_is_safe(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="concurrent-quota@example.com"
    )
    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    # gpt-4o with 100 output tokens (~$0.00100250) -> cap $0.0015 allows exactly 1 concurrent reservation
    settings = Settings(
        quota_daily_usd_per_user=Decimal("0.00150000"),
        quota_default_estimated_output_tokens=100,
    )
    from app.schemas.chat import ChatCompletionRequest, ChatMessage

    body = ChatCompletionRequest(
        model="gpt-4o",
        messages=[ChatMessage(role="user", content="Hello")],
    )

    r1, r2 = await asyncio.gather(
        acquire_quota_reservation(
            sqlite_session_factory,
            redis_svc,
            user_id=user.id,
            api_key_id=api_key.id,
            body=body,
            candidates=[("openai", "gpt-4o")],
            settings=settings,
        ),
        acquire_quota_reservation(
            sqlite_session_factory,
            redis_svc,
            user_id=user.id,
            api_key_id=api_key.id,
            body=body,
            candidates=[("openai", "gpt-4o")],
            settings=settings,
        ),
        return_exceptions=True,
    )

    successes = [r for r in (r1, r2) if not isinstance(r, Exception)]
    failures = [r for r in (r1, r2) if isinstance(r, Exception)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert getattr(failures[0], "status_code", None) == 429

    # Duplicate release on r_ok is idempotent and does not disturb a subsequent reservation
    res = successes[0]
    await release_quota_reservation(res, redis_svc)
    await release_quota_reservation(res, redis_svc)

    r3 = await acquire_quota_reservation(
        sqlite_session_factory,
        redis_svc,
        user_id=user.id,
        api_key_id=api_key.id,
        body=body,
        candidates=[("openai", "gpt-4o")],
        settings=settings,
    )
    assert r3 is not None
    await release_quota_reservation(r3, redis_svc)


async def test_lock_ownership_and_expired_reservation_cleanup() -> None:
    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    assert await redis_svc.acquire_lock("lco:quota:v1:lock:test", "tok-a", 5000) is True
    assert await redis_svc.acquire_lock("lco:quota:v1:lock:test", "tok-b", 5000) is False
    # Wrong token cannot renew or release
    assert await redis_svc.renew_lock("lco:quota:v1:lock:test", "tok-b", 5000) is False
    assert await redis_svc.release_lock("lco:quota:v1:lock:test", "tok-b") is False
    assert await redis_svc.release_lock("lco:quota:v1:lock:test", "tok-a") is True

    # Expired reservation in ZSet is automatically pruned on next reserve
    scope_keys = ["lco:quota:v1:amt:s1", "lco:quota:v1:exp:s1"]
    assert (
        await redis_svc.reserve_quota(
            scope_keys=scope_keys,
            reservation_id="stale-id",
            est_micros=900,
            now_ms=1000,
            expires_at_ms=2000,
            key_ttl_seconds=60,
            committed_and_limits=[0, 1000],
        )
        is True
    )
    # Before expiry -> blocked
    assert (
        await redis_svc.reserve_quota(
            scope_keys=scope_keys,
            reservation_id="new-id",
            est_micros=500,
            now_ms=1500,
            expires_at_ms=5000,
            key_ttl_seconds=60,
            committed_and_limits=[0, 1000],
        )
        is False
    )
    # After expiry (now_ms >= 2000) -> stale-id pruned and new-id succeeds
    assert (
        await redis_svc.reserve_quota(
            scope_keys=scope_keys,
            reservation_id="new-id",
            est_micros=500,
            now_ms=2500,
            expires_at_ms=5000,
            key_ttl_seconds=60,
            committed_and_limits=[0, 1000],
        )
        is True
    )
    assert "stale-id" not in fake_redis._hashes["lco:quota:v1:amt:s1"]


async def test_lease_renewal_for_long_running_request_and_abort_on_lost_lease() -> None:
    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]
    scope_keys = ["lco:quota:v1:amt:s2", "lco:quota:v1:exp:s2"]

    await redis_svc.reserve_quota(
        scope_keys=scope_keys,
        reservation_id="long-req",
        est_micros=100,
        now_ms=1000,
        expires_at_ms=2000,
        key_ttl_seconds=60,
        committed_and_limits=[0, 1000],
    )
    reservation = quota_service.QuotaReservation(
        reservation_id="long-req",
        scope_keys=scope_keys,
        est_micros=100,
        lease_seconds=0.1,  # type: ignore[arg-type]
    )

    async def _slow_ok() -> str:
        await asyncio.sleep(0.14)
        return "done"

    assert await run_with_quota_lease(reservation, redis_svc, _slow_ok()) == "done"
    assert fake_redis._zsets["lco:quota:v1:exp:s2"]["long-req"] > 2000.0

    # Lost lease cancels upstream task and raises 503
    await release_quota_reservation(reservation, redis_svc)
    cancelled_flag = False

    async def _slow_abort() -> str:
        nonlocal cancelled_flag
        try:
            await asyncio.sleep(1.0)
            return "never"
        except asyncio.CancelledError:
            cancelled_flag = True
            raise

    with pytest.raises(Exception) as exc_info:
        await run_with_quota_lease(reservation, redis_svc, _slow_abort())
    assert getattr(exc_info.value, "status_code", None) == 503
    assert cancelled_flag is True


async def test_redis_and_postgres_outages_fail_closed_when_budget_configured(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="outage-quota@example.com"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Upstream must not be called during quota outage")

    # 1. Redis outage -> 503
    app_redis_down = _build_quota_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=FakeAsyncRedis(should_fail=True),
        daily_user=Decimal("1.00"),
    )
    try:
        async with await create_test_client(app_redis_down) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app_redis_down.state.http_client.aclose()
    assert r1.status_code == 503


async def test_fallback_max_reservation_actual_overrun_and_cache_hit_bypass(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="fallback-quota@example.com"
    )
    fake_redis = FakeAsyncRedis()

    # Cap $0.0005/day: gpt-4o-mini estimated ~$0.00006 passes, ollama fails 503,
    # fallback gpt-4o-mini returns 50000 tokens ($0.05000) exceeding estimate -> next call gets 429,
    # while exact cache hit still bypasses quota and succeeds!
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock.ollama.local":
            return httpx.Response(status_code=503, json={"error": "down"})
        return _ok_chat_response("gpt-4o-mini", prompt_tokens=10000, completion_tokens=50000)

    app = _build_quota_app(
        sqlite_session_factory,
        handler=handler,
        redis_client=fake_redis,
        daily_user=Decimal("0.00050000"),
        allow_cloud_fallback=True,
    )
    try:
        async with await create_test_client(app) as client:
            # 1. Auto fallback succeeds; actual cost exceeds estimate and is recorded truthfully
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "auto",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r1.status_code == 200

            # 2. Exact cache hit for gpt-4o-mini bypasses quota even though user is over budget
            r_cached = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r_cached.status_code == 200

            # 3. New uncached request is blocked with 429
            r_blocked = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Different prompt"}],
                },
            )
            assert r_blocked.status_code == 429
    finally:
        await app.state.http_client.aclose()

    # Reservation was released cleanly
    assert all(len(v) == 0 for v in fake_redis._hashes.values())

    async with sqlite_session_factory() as session:
        costs = (await session.execute(select(CostRecord))).scalars().all()
        assert any(c.actual_cost_usd > Decimal("0.00050000") for c in costs)


async def test_postgres_outage_semantic_cache_bypass_and_failure_cleanup(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    user, api_key, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="pg-sem-quota@example.com"
    )
    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    # 1. PostgreSQL outage during quota check -> fails closed with 503
    from sqlalchemy.exc import OperationalError
    from app.schemas.chat import ChatCompletionRequest, ChatMessage

    async def _broken_sum(*args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception("db down"))

    monkeypatch.setattr(quota_service, "_sum_spend_micros", _broken_sum)
    with pytest.raises(Exception) as pg_exc:
        await acquire_quota_reservation(
            sqlite_session_factory,
            redis_svc,
            user_id=user.id,
            api_key_id=api_key.id,
            body=ChatCompletionRequest(
                model="gpt-4o", messages=[ChatMessage(role="user", content="Hi")]
            ),
            candidates=[("openai", "gpt-4o")],
            settings=Settings(quota_daily_usd_per_user=Decimal("1.00")),
        )
    assert getattr(pg_exc.value, "status_code", None) == 503
    # Coordination lock was released cleanly even on DB error
    assert not any(k.startswith("lco:quota:v1:lock:") for k in fake_redis._store)

    monkeypatch.undo()

    # 2. Provider failure releases reservation cleanly
    def failing_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=503, json={"error": "upstream down"})

    app_fail = _build_quota_app(
        sqlite_session_factory,
        handler=failing_handler,
        redis_client=fake_redis,
        daily_user=Decimal("1.00"),
    )
    try:
        async with await create_test_client(app_fail) as client:
            r_fail = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_fail.status_code == 502
    finally:
        await app_fail.state.http_client.aclose()
    assert all(len(v) == 0 for v in fake_redis._hashes.values())

    # 3. Semantic cache hit bypasses quota check even when user is over budget
    from app.providers.base import ProviderCompletionResponse
    from app.services.semantic_cache_service import SemanticCacheLookupResult

    async def _fake_semantic_hit(*args, **kwargs):
        return SemanticCacheLookupResult(
            hit=ProviderCompletionResponse(
                provider_name="openai",
                model_name="gpt-4o-mini",
                content="Semantic cached",
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                finish_reason="stop",
            )
        )

    monkeypatch.setattr(
        "app.api.chat.lookup_semantic_cache",
        _fake_semantic_hit,
    )
    app_sem = _build_quota_app(
        sqlite_session_factory,
        handler=failing_handler,
        redis_client=fake_redis,
        daily_user=Decimal("0.00000000"),
        semantic_cache_enabled=True,
    )
    try:
        async with await create_test_client(app_sem) as client:
            r_sem = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r_sem.status_code == 200
            assert r_sem.json()["choices"][0]["message"]["content"] == "Semantic cached"
    finally:
        await app_sem.state.http_client.aclose()


async def test_quota_status_endpoint_auth_isolation_clamping_and_disabled(
    sqlite_session_factory,
) -> None:
    from datetime import datetime, timedelta, timezone
    from app.models import APIKey
    from app.services.api_key_service import create_user_api_key, revoke_user_api_key
    from app.services.auth_service import create_access_token

    await seed_default_pricing(sqlite_session_factory)
    user_a, key_a1, raw_a1 = await seed_test_api_key(
        sqlite_session_factory, email="quota-api-a@example.com", name="active-key-1"
    )
    user_b, key_b1, _ = await seed_test_api_key(
        sqlite_session_factory, email="quota-api-b@example.com", name="other-user-key"
    )
    async with sqlite_session_factory() as session:
        key_a_revoked, _ = await create_user_api_key(
            session, user_id=user_a.id, name="revoked-key"
        )
        await revoke_user_api_key(session, user_id=user_a.id, key_id=key_a_revoked.id)
        key_a_expired, _ = await create_user_api_key(
            session,
            user_id=user_a.id,
            name="expired-key",
            expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        now = datetime.now(timezone.utc)
        # User A live spend: $0.00045, plus a $0 cache hit, plus User B spend $1.00
        req_a = APIRequest(
            request_id="req_q_a1",
            api_key_id=key_a1.id,
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=10,
            cache_hit=False,
            created_at=now,
        )
        req_a_cache = APIRequest(
            request_id="req_q_a_cache",
            api_key_id=key_a1.id,
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=2,
            cache_hit=True,
            cache_type="exact",
            created_at=now,
        )
        req_b = APIRequest(
            request_id="req_q_b1",
            api_key_id=key_b1.id,
            model_requested="gpt-4o",
            model_used="gpt-4o",
            status_code=200,
            latency_ms=20,
            cache_hit=False,
            created_at=now,
        )
        session.add_all([req_a, req_a_cache, req_b])
        await session.flush()
        session.add_all(
            [
                CostRecord(
                    api_request_id=req_a.id,
                    actual_cost_usd=Decimal("0.00045000"),
                    currency="USD",
                ),
                CostRecord(
                    api_request_id=req_a_cache.id,
                    actual_cost_usd=Decimal("0.00500000"),  # excluded because cache_hit=True
                    currency="USD",
                ),
                CostRecord(
                    api_request_id=req_b.id,
                    actual_cost_usd=Decimal("1.00000000"),
                    currency="USD",
                ),
            ]
        )
        await session.commit()

    def noop_handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("No upstream call expected")

    # 1. Configured daily user ($0.0003 < spent $0.00045 -> clamped 0), unlimited monthly, daily key $0.001
    app = _build_quota_app(
        sqlite_session_factory,
        handler=noop_handler,
        daily_user=Decimal("0.00030000"),
        monthly_user=None,
        daily_key=Decimal("0.00100000"),
    )
    app.state.settings = app.state.settings.model_copy(
        update={"jwt_secret_key": SecretStr("test-secret-key-at-least-32-chars-long!!")}
    )
    token_a, _ = create_access_token(user_a.id, app.state.settings)

    try:
        async with await create_test_client(app) as client:
            unauth = await client.get("/api/v1/analytics/quota")
            assert unauth.status_code == 401

            resp = await client.get(
                "/api/v1/analytics/quota",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["quota_enabled"] is True
            assert body["currency"] == "USD"
            assert body["daily_user"]["limit_usd"] == "0.00030000"
            assert body["daily_user"]["spent_usd"] == "0.00045000"
            assert body["daily_user"]["remaining_usd"] == "0.00000000"
            assert body["monthly_user"]["limit_usd"] is None
            assert body["monthly_user"]["spent_usd"] == "0.00045000"
            assert body["monthly_user"]["remaining_usd"] is None
            assert body["daily_api_key_limit_usd"] == "0.00100000"
            assert len(body["api_keys"]) == 1
            assert body["api_keys"][0]["name"] == "active-key-1"
            assert body["api_keys"][0]["daily_spent_usd"] == "0.00045000"
            assert body["api_keys"][0]["daily_remaining_usd"] == "0.00055000"
            assert "key_hash" not in str(body)
            assert raw_a1 not in str(body)
            assert "other-user-key" not in str(body)
            assert "revoked-key" not in str(body)
            assert "expired-key" not in str(body)

            # 2. Disabled quota system -> null limits & remaining even if cap values exist
            app.state.settings = app.state.settings.model_copy(update={"quota_enabled": False})
            disabled_resp = await client.get(
                "/api/v1/analytics/quota",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert disabled_resp.status_code == 200
            d_body = disabled_resp.json()
            assert d_body["quota_enabled"] is False
            assert d_body["daily_user"]["limit_usd"] is None
            assert d_body["daily_user"]["remaining_usd"] is None
            assert d_body["daily_api_key_limit_usd"] is None
            assert d_body["api_keys"][0]["daily_remaining_usd"] is None
    finally:
        await app.state.http_client.aclose()


async def test_quota_429_and_rate_limit_429_are_distinguishable(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="distinguish-429@example.com"
    )
    fake_redis = FakeAsyncRedis()

    def ok_handler(_: httpx.Request) -> httpx.Response:
        return _ok_chat_response("gpt-4o-mini", prompt_tokens=10, completion_tokens=5)

    # 1. Quota-exceeded 429 includes QUOTA_EXCEEDED error_code and X-Error-Code header
    app_quota = _build_quota_app(
        sqlite_session_factory,
        handler=ok_handler,
        redis_client=fake_redis,
        daily_user=Decimal("0.00000000"),
    )
    try:
        async with await create_test_client(app_quota) as client:
            q_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
        assert q_resp.status_code == 429
        assert q_resp.headers.get("x-error-code") == "QUOTA_EXCEEDED"
        assert q_resp.json()["error"]["error_code"] == "QUOTA_EXCEEDED"
    finally:
        await app_quota.state.http_client.aclose()

    # 2. Rate-limit 429 includes Retry-After and does not carry QUOTA_EXCEEDED
    app_rl = _build_quota_app(
        sqlite_session_factory,
        handler=ok_handler,
        redis_client=FakeAsyncRedis(),
        daily_user=None,
    )
    app_rl.state.settings = app_rl.state.settings.model_copy(
        update={"rate_limit_chat_per_api_key_per_minute": 1}
    )
    try:
        async with await create_test_client(app_rl) as client:
            assert (
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
                )
            ).status_code == 200
            rl_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
        assert rl_resp.status_code == 429
        assert int(rl_resp.headers["retry-after"]) >= 1
        assert rl_resp.headers.get("x-error-code") is None
        assert "error_code" not in rl_resp.json()["error"]
    finally:
        await app_rl.state.http_client.aclose()
