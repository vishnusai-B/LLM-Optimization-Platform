import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, BudgetAlert, CostRecord
from app.services import alert_service
from app.services.alert_service import evaluate_budget_alerts
from app.services.pricing_seed import seed_default_pricing
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, seed_test_api_key, create_test_client


async def _insert_spend(
    session_factory,
    *,
    api_key_id: uuid.UUID,
    amount_usd: Decimal,
    created_at: datetime,
) -> None:
    async with session_factory() as session:
        req = APIRequest(
            request_id=f"req_alert_{uuid.uuid4().hex[:12]}",
            api_key_id=api_key_id,
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=10,
            cache_hit=False,
            created_at=created_at,
        )
        session.add(req)
        await session.flush()
        session.add(
            CostRecord(
                api_request_id=req.id,
                actual_cost_usd=amount_usd,
                currency="USD",
                created_at=created_at,
            )
        )
        await session.commit()


async def test_alert_thresholds_progression_and_no_duplicates(
    sqlite_session_factory,
) -> None:
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-prog@example.com"
    )
    now = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
    settings = Settings(
        quota_enabled=True,
        quota_daily_usd_per_user=Decimal("10.00000000"),
        quota_monthly_usd_per_user=None,
    )

    # 10. Zero spend -> no alerts
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user.id, settings=settings, now=now
        )
        == 0
    )

    # 1. Spend below 50% ($4.99999999) -> exact Decimal comparison -> no alerts
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=api_key.id,
        amount_usd=Decimal("4.99999999"),
        created_at=now,
    )
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user.id, settings=settings, now=now
        )
        == 0
    )

    # 2. Crossing 50% ($5.00000000) -> 1 info alert
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=api_key.id,
        amount_usd=Decimal("0.00000001"),
        created_at=now,
    )
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user.id, settings=settings, now=now
        )
        == 1
    )

    # 5. Repeated evaluation does not duplicate
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user.id, settings=settings, now=now
        )
        == 0
    )

    # 4. Jumping to >=100% ($10.50 total) creates 80% warning + 100% critical
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=api_key.id,
        amount_usd=Decimal("5.50000000"),
        created_at=now,
    )
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user.id, settings=settings, now=now
        )
        == 2
    )

    async with sqlite_session_factory() as session:
        alerts = (
            await session.execute(
                select(BudgetAlert)
                .where(BudgetAlert.user_id == user.id)
                .order_by(BudgetAlert.threshold_pct.asc())
            )
        ).scalars().all()
        assert [(a.threshold_pct, a.severity, a.period_key) for a in alerts] == [
            (50, "info", "2026-11-22"),
            (80, "warning", "2026-11-22"),
            (100, "critical", "2026-11-22"),
        ]


async def test_jump_from_below_50_to_85_creates_both_50_and_80_and_independent_scopes(
    sqlite_session_factory,
) -> None:
    user_a, key_a, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-jump-a@example.com"
    )
    user_b, _, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-jump-b@example.com"
    )
    day1 = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
    day2 = day1 + timedelta(days=1)

    settings = Settings(
        quota_enabled=True,
        quota_daily_usd_per_user=Decimal("10.00000000"),
        quota_monthly_usd_per_user=Decimal("100.00000000"),
    )

    # $8.50 on day1 -> daily 85% (50% + 80%), monthly 8.5% (no monthly alert)
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=key_a.id,
        amount_usd=Decimal("8.50000000"),
        created_at=day1,
    )
    created_day1 = await evaluate_budget_alerts(
        sqlite_session_factory, user_id=user_a.id, settings=settings, now=day1
    )
    assert created_day1 == 2

    # On day2, $55.00 -> daily 550% (50, 80, 100 for 2026-11-23), monthly $63.50 = 63.5% (50 for 2026-11)
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=key_a.id,
        amount_usd=Decimal("55.00000000"),
        created_at=day2,
    )
    created_day2 = await evaluate_budget_alerts(
        sqlite_session_factory, user_id=user_a.id, settings=settings, now=day2
    )
    assert created_day2 == 4

    # User B has zero alerts (user isolation)
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory, user_id=user_b.id, settings=settings, now=day2
        )
        == 0
    )

    async with sqlite_session_factory() as session:
        b_alerts = (
            await session.execute(select(BudgetAlert).where(BudgetAlert.user_id == user_b.id))
        ).scalars().all()
        assert b_alerts == []


async def test_disabled_unlimited_and_zero_budget_policies(
    sqlite_session_factory,
) -> None:
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-edge@example.com"
    )
    now = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=api_key.id,
        amount_usd=Decimal("1.00000000"),
        created_at=now,
    )

    # Disabled quota -> 0 alerts
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory,
            user_id=user.id,
            settings=Settings(quota_enabled=False, quota_daily_usd_per_user=Decimal("0.50")),
            now=now,
        )
        == 0
    )

    # Unlimited -> 0 alerts
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory,
            user_id=user.id,
            settings=Settings(
                quota_enabled=True,
                quota_daily_usd_per_user=None,
                quota_monthly_usd_per_user=None,
            ),
            now=now,
        )
        == 0
    )

    # Zero budget with positive spend -> only 100% critical alert
    assert (
        await evaluate_budget_alerts(
            sqlite_session_factory,
            user_id=user.id,
            settings=Settings(
                quota_enabled=True,
                quota_daily_usd_per_user=Decimal("0.00000000"),
                quota_monthly_usd_per_user=None,
            ),
            now=now,
        )
        == 1
    )
    async with sqlite_session_factory() as session:
        alerts = (
            await session.execute(select(BudgetAlert).where(BudgetAlert.user_id == user.id))
        ).scalars().all()
        assert len(alerts) == 1
        assert alerts[0].threshold_pct == 100
        assert alerts[0].severity == "critical"


async def test_concurrent_alert_evaluation_produces_no_duplicates(
    sqlite_session_factory,
) -> None:
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-conc@example.com"
    )
    now = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
    await _insert_spend(
        sqlite_session_factory,
        api_key_id=api_key.id,
        amount_usd=Decimal("8.00000000"),
        created_at=now,
    )
    settings = Settings(
        quota_enabled=True,
        quota_daily_usd_per_user=Decimal("10.00000000"),
    )

    await asyncio.gather(
        *[
            evaluate_budget_alerts(
                sqlite_session_factory, user_id=user.id, settings=settings, now=now
            )
            for _ in range(5)
        ]
    )

    async with sqlite_session_factory() as session:
        alerts = (
            await session.execute(select(BudgetAlert).where(BudgetAlert.user_id == user.id))
        ).scalars().all()
        assert {(a.threshold_pct, a.severity) for a in alerts} == {
            (50, "info"),
            (80, "warning"),
        }
        assert len(alerts) == 2


async def test_alert_failure_never_fails_successful_chat_completion(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="alerts-resilient@example.com"
    )

    async def _broken_sum(*args, **kwargs):
        raise RuntimeError("Simulated alert DB failure")

    monkeypatch.setattr(alert_service, "_sum_spend_micros", _broken_sum)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-alert-ok",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Still succeeds"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            },
        )

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
        openai_base_url="https://mock.openai.local/v1",
        quota_enabled=True,
        quota_daily_usd_per_user=Decimal("1.00"),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Still succeeds"


async def test_budget_alerts_api_retrieval_filtering_limits_and_acknowledgement(
    sqlite_session_factory,
) -> None:
    from app.services.auth_service import create_access_token

    user_a, _, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-api-a@example.com"
    )
    user_b, _, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-api-b@example.com"
    )
    user_c, _, _ = await seed_test_api_key(
        sqlite_session_factory, email="alerts-api-c@example.com"
    )

    t1 = datetime(2026, 11, 22, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 22, 11, 0, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)

    async with sqlite_session_factory() as session:
        a_daily_old = BudgetAlert(
            user_id=user_a.id,
            scope="daily_user",
            period_key="2026-11-22",
            threshold_pct=50,
            severity="info",
            spent_usd=Decimal("0.00000015"),
            limit_usd=Decimal("0.00000030"),
            created_at=t1,
        )
        a_monthly_mid = BudgetAlert(
            user_id=user_a.id,
            scope="monthly_user",
            period_key="2026-11",
            threshold_pct=80,
            severity="warning",
            spent_usd=Decimal("8.00000000"),
            limit_usd=Decimal("10.00000000"),
            created_at=t2,
        )
        a_daily_new = BudgetAlert(
            user_id=user_a.id,
            scope="daily_user",
            period_key="2026-11-22",
            threshold_pct=80,
            severity="warning",
            spent_usd=Decimal("0.00000024"),
            limit_usd=Decimal("0.00000030"),
            created_at=t3,
        )
        b_alert = BudgetAlert(
            user_id=user_b.id,
            scope="daily_user",
            period_key="2026-11-22",
            threshold_pct=100,
            severity="critical",
            spent_usd=Decimal("1.00000000"),
            limit_usd=Decimal("1.00000000"),
            created_at=t3,
        )
        session.add_all([a_daily_old, a_monthly_mid, a_daily_new, b_alert])
        await session.commit()
        await session.refresh(a_daily_old)
        await session.refresh(b_alert)
        a_old_id = a_daily_old.id
        b_alert_id = b_alert.id

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("test-secret-key-at-least-32-chars-long!!"),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]

    token_a, _ = create_access_token(user_a.id, settings)
    token_c, _ = create_access_token(user_c.id, settings)

    async with await create_test_client(app) as client:
        # 2. Unauthenticated rejected
        assert (await client.get("/api/v1/analytics/alerts")).status_code == 401
        assert (
            await client.patch(f"/api/v1/analytics/alerts/{a_old_id}/acknowledge")
        ).status_code == 401

        # 7. Empty results for user C
        r_empty = await client.get(
            "/api/v1/analytics/alerts",
            headers={"Authorization": f"Bearer {token_c}"},
        )
        assert r_empty.status_code == 200
        assert r_empty.json() == {"items": []}

        # 1, 3, 4, 12. Authenticated retrieval, user isolation, newest-first order, Decimal serialization
        r_all = await client.get(
            "/api/v1/analytics/alerts",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_all.status_code == 200
        items = r_all.json()["items"]
        assert len(items) == 3
        assert [i["threshold_pct"] for i in items] == [80, 80, 50]
        assert [i["scope"] for i in items] == ["daily_user", "monthly_user", "daily_user"]
        assert items[2]["spent_usd"] == "0.00000015"
        assert items[2]["limit_usd"] == "0.00000030"
        assert items[2]["acknowledged_at"] is None
        assert str(b_alert_id) not in str(items)

        # 5. Scope filtering
        r_monthly = await client.get(
            "/api/v1/analytics/alerts?scope=monthly_user",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_monthly.status_code == 200
        assert len(r_monthly.json()["items"]) == 1
        assert r_monthly.json()["items"][0]["scope"] == "monthly_user"
        assert (
            await client.get(
                "/api/v1/analytics/alerts?scope=invalid",
                headers={"Authorization": f"Bearer {token_a}"},
            )
        ).status_code == 422

        # 6. Limit validation
        r_lim = await client.get(
            "/api/v1/analytics/alerts?limit=2",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_lim.status_code == 200
        assert len(r_lim.json()["items"]) == 2
        assert (
            await client.get(
                "/api/v1/analytics/alerts?limit=0",
                headers={"Authorization": f"Bearer {token_a}"},
            )
        ).status_code == 422
        assert (
            await client.get(
                "/api/v1/analytics/alerts?limit=101",
                headers={"Authorization": f"Bearer {token_a}"},
            )
        ).status_code == 422

        # 8 & 9. Acknowledge + idempotent repeat
        r_ack1 = await client.patch(
            f"/api/v1/analytics/alerts/{a_old_id}/acknowledge",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_ack1.status_code == 200
        first_ack_at = r_ack1.json()["acknowledged_at"]
        assert first_ack_at is not None

        r_ack2 = await client.patch(
            f"/api/v1/analytics/alerts/{a_old_id}/acknowledge",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_ack2.status_code == 200
        assert r_ack2.json()["acknowledged_at"] == first_ack_at

        # 10. Non-owned and missing alert both return 404 with identical message
        r_other = await client.patch(
            f"/api/v1/analytics/alerts/{b_alert_id}/acknowledge",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        r_missing = await client.patch(
            f"/api/v1/analytics/alerts/{uuid.uuid4()}/acknowledge",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_other.status_code == 404
        assert r_missing.status_code == 404
        assert r_other.json() == r_missing.json()

        # 11. Invalid UUID returns 422
        r_bad_uuid = await client.patch(
            "/api/v1/analytics/alerts/not-a-uuid/acknowledge",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert r_bad_uuid.status_code == 422
