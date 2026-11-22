from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid

from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, UsageRecord
from tests.conftest import create_test_client, seed_test_api_key


def _build_analytics_app(sqlite_session_factory):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("analytics-test-jwt-secret-32-chars!!"),
        jwt_algorithm="HS256",
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    return app


async def _register_and_login(client, email: str) -> str:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    return login.json()["access_token"]


async def _seed_request_row(
    session,
    *,
    api_key_id: uuid.UUID,
    model_requested: str = "gpt-4o-mini",
    model_used: str | None = "gpt-4o-mini",
    status_code: int = 200,
    latency_ms: int = 20,
    cache_hit: bool = False,
    cache_type: str | None = None,
    tokens: int | None = 100,
    actual_cost: Decimal | None = Decimal("0.00010000"),
    baseline_cost: Decimal | None = Decimal("0.00100000"),
    savings: Decimal | None = Decimal("0.00090000"),
    created_at: datetime | None = None,
) -> None:
    req = APIRequest(
        request_id=f"req_{uuid.uuid4().hex}",
        api_key_id=api_key_id,
        model_requested=model_requested,
        model_used=model_used,
        status_code=status_code,
        latency_ms=latency_ms,
        cache_hit=cache_hit,
        cache_type=cache_type,
        created_at=created_at or datetime.now(timezone.utc),
    )
    session.add(req)
    await session.flush()

    if tokens is not None:
        session.add(
            UsageRecord(
                api_request_id=req.id,
                input_tokens=tokens,
                output_tokens=0,
                total_tokens=tokens,
            )
        )
    if actual_cost is not None:
        session.add(
            CostRecord(
                api_request_id=req.id,
                actual_cost_usd=actual_cost,
                baseline_cost_usd=baseline_cost,
                savings_usd=savings,
                currency="USD",
            )
        )


async def test_analytics_endpoints_require_authentication(sqlite_session_factory) -> None:
    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        r_overview = await client.get("/api/v1/analytics/overview")
        r_requests = await client.get("/api/v1/analytics/requests")

    assert r_overview.status_code == 401
    assert "error" in r_overview.json()
    assert r_requests.status_code == 401
    assert "error" in r_requests.json()


async def test_analytics_empty_data_returns_valid_zeros(sqlite_session_factory) -> None:
    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        token = await _register_and_login(client, "empty-analytics@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        r_overview = await client.get("/api/v1/analytics/overview", headers=headers)
        r_requests = await client.get("/api/v1/analytics/requests", headers=headers)

    assert r_overview.status_code == 200
    body = r_overview.json()
    assert body["summary"]["total_requests"] == 0
    assert body["summary"]["cache_hits"] == 0
    assert Decimal(body["summary"]["actual_cost_usd"]) == Decimal("0")
    assert body["summary"]["estimated_baseline_cost_usd"] is None
    assert body["summary"]["estimated_savings_usd"] is None
    assert body["daily_series"] == []
    assert body["model_breakdown"] == []

    assert r_requests.status_code == 200
    assert r_requests.json() == {"items": [], "total": 0, "limit": 20, "offset": 0}


async def test_analytics_overview_pagination_and_user_isolation(
    sqlite_session_factory,
) -> None:
    user_a, key_a, _ = await seed_test_api_key(
        sqlite_session_factory, email="analytics-a@example.com"
    )
    _, key_b, _ = await seed_test_api_key(
        sqlite_session_factory, email="analytics-b@example.com"
    )

    now = datetime.now(timezone.utc)
    async with sqlite_session_factory() as session:
        await _seed_request_row(
            session,
            api_key_id=key_a.id,
            tokens=150,
            actual_cost=Decimal("0.00020000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00080000"),
            created_at=now - timedelta(minutes=2),
        )
        await _seed_request_row(
            session,
            api_key_id=key_a.id,
            cache_hit=True,
            cache_type="exact",
            tokens=0,
            actual_cost=Decimal("0.00000000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00100000"),
            created_at=now - timedelta(minutes=1),
        )
        await _seed_request_row(
            session,
            api_key_id=key_a.id,
            cache_hit=True,
            cache_type="semantic",
            tokens=0,
            actual_cost=Decimal("0.00000000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00100000"),
            created_at=now,
        )
        # User B request must never appear in User A's analytics
        await _seed_request_row(
            session,
            api_key_id=key_b.id,
            model_requested="gpt-4o",
            model_used="gpt-4o",
            tokens=9999,
            actual_cost=Decimal("0.99000000"),
            baseline_cost=Decimal("1.00000000"),
            savings=Decimal("0.01000000"),
            created_at=now,
        )
        await session.commit()

    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        login_a = await client.post(
            "/api/v1/auth/login",
            json={"email": user_a.email, "password": "TestPassword123!"},
        )
        assert login_a.status_code == 200
        headers_a = {"Authorization": f"Bearer {login_a.json()['access_token']}"}

        r_overview = await client.get("/api/v1/analytics/overview?days=30", headers=headers_a)
        assert r_overview.status_code == 200
        ov = r_overview.json()
        assert ov["summary"]["total_requests"] == 3
        assert ov["summary"]["cache_hits"] == 2
        assert ov["summary"]["exact_cache_hits"] == 1
        assert ov["summary"]["semantic_cache_hits"] == 1
        assert ov["summary"]["provider_requests"] == 1
        assert ov["summary"]["total_tokens"] == 150
        assert ov["summary"]["actual_cost_usd"] == "0.00020000"
        assert ov["summary"]["estimated_baseline_cost_usd"] == "0.00300000"
        assert ov["summary"]["estimated_savings_usd"] == "0.00280000"
        assert len(ov["daily_series"]) == 1
        assert len(ov["model_breakdown"]) == 1
        assert ov["model_breakdown"][0]["model"] == "gpt-4o-mini"

        r_page = await client.get(
            "/api/v1/analytics/requests?limit=2&offset=1&days=30",
            headers=headers_a,
        )
        assert r_page.status_code == 200
        page = r_page.json()
        assert page["total"] == 3
        assert page["limit"] == 2
        assert page["offset"] == 1
        assert len(page["items"]) == 2
        assert page["items"][0]["cache_type"] == "exact"


async def test_analytics_incomplete_pricing_returns_nullable_estimates(
    sqlite_session_factory,
) -> None:
    user, key, _ = await seed_test_api_key(
        sqlite_session_factory, email="partial-api@example.com"
    )
    async with sqlite_session_factory() as session:
        await _seed_request_row(
            session,
            api_key_id=key.id,
            actual_cost=Decimal("0.00010000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00090000"),
        )
        await _seed_request_row(
            session,
            api_key_id=key.id,
            model_used=None,
            status_code=502,
            tokens=None,
            actual_cost=None,
            baseline_cost=None,
            savings=None,
        )
        await session.commit()

    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": user.email, "password": "TestPassword123!"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        resp = await client.get("/api/v1/analytics/overview", headers=headers)

    assert resp.status_code == 200
    summary = resp.json()["summary"]
    assert summary["total_requests"] == 2
    assert summary["actual_cost_usd"] == "0.00010000"
    assert summary["estimated_baseline_cost_usd"] is None
    assert summary["estimated_savings_usd"] is None
    assert summary["estimated_savings_percentage"] is None


@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/analytics/overview?days=0",
        "/api/v1/analytics/overview?days=91",
        "/api/v1/analytics/requests?limit=0",
        "/api/v1/analytics/requests?limit=101",
        "/api/v1/analytics/requests?offset=-1",
        "/api/v1/analytics/requests?days=0",
        "/api/v1/analytics/requests?days=91",
    ],
)
async def test_analytics_query_param_validation(sqlite_session_factory, url: str) -> None:
    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        token = await _register_and_login(client, f"val-{uuid.uuid4().hex[:8]}@example.com")
        resp = await client.get(url, headers={"Authorization": f"Bearer {token}"})

    assert resp.status_code == 422


async def test_recent_requests_filters_by_days_window(sqlite_session_factory) -> None:
    user, key, _ = await seed_test_api_key(
        sqlite_session_factory, email="days-filter@example.com"
    )
    now = datetime.now(timezone.utc)
    old_ts = now - timedelta(days=3)

    async with sqlite_session_factory() as session:
        # 2 requests today (inside days=1)
        await _seed_request_row(
            session,
            api_key_id=key.id,
            model_requested="today-newer",
            model_used="today-newer",
            created_at=now,
        )
        await _seed_request_row(
            session,
            api_key_id=key.id,
            model_requested="today-older",
            model_used="today-older",
            created_at=now - timedelta(seconds=10),
        )
        # 1 request 3 days ago (outside days=1, inside days=7)
        await _seed_request_row(
            session,
            api_key_id=key.id,
            model_requested="three-days-ago",
            model_used="three-days-ago",
            created_at=old_ts,
        )
        await session.commit()

    app = _build_analytics_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": user.email, "password": "TestPassword123!"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        r_day1 = await client.get(
            "/api/v1/analytics/requests?days=1&limit=1&offset=1",
            headers=headers,
        )
        assert r_day1.status_code == 200
        day1_body = r_day1.json()
        assert day1_body["total"] == 2
        assert len(day1_body["items"]) == 1
        assert day1_body["items"][0]["model_requested"] == "today-older"

        r_day7 = await client.get(
            "/api/v1/analytics/requests?days=7&limit=10&offset=0",
            headers=headers,
        )
        assert r_day7.status_code == 200
        day7_body = r_day7.json()
        assert day7_body["total"] == 3
        assert len(day7_body["items"]) == 3
