from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid

from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, LLMProvider, UsageRecord
from tests.conftest import create_test_client, seed_test_api_key


def _build_app(sqlite_session_factory):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("optimization-analytics-jwt-secret-32c"),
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


async def _seed_opt_row(
    session,
    *,
    api_key_id: uuid.UUID,
    model_requested: str = "gpt-4o-mini",
    model_used: str | None = "gpt-4o-mini",
    provider_name: str | None = "openai",
    provider_id: uuid.UUID | None = None,
    routing_used: bool | None = False,
    status_code: int = 200,
    latency_ms: int = 20,
    cache_hit: bool = False,
    cache_type: str | None = None,
    tokens: int | None = 100,
    actual_cost: Decimal | None = Decimal("0.00010000"),
    baseline_cost: Decimal | None = Decimal("0.00100000"),
    legacy_savings: Decimal | None = Decimal("0.00090000"),
    avoided_cost: Decimal | None = None,
    savings_source: str | None = None,
    created_at: datetime | None = None,
) -> None:
    req = APIRequest(
        request_id=f"req_{uuid.uuid4().hex}",
        api_key_id=api_key_id,
        model_requested=model_requested,
        model_used=model_used,
        provider_name=provider_name,
        routing_used=routing_used,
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
                provider_id=provider_id,
                input_tokens=tokens // 2,
                output_tokens=tokens - (tokens // 2),
                total_tokens=tokens,
            )
        )

    if actual_cost is not None:
        session.add(
            CostRecord(
                api_request_id=req.id,
                actual_cost_usd=actual_cost,
                baseline_cost_usd=baseline_cost,
                savings_usd=legacy_savings,
                avoided_cost_usd=avoided_cost,
                savings_source=savings_source,
                currency="USD",
            )
        )


async def test_optimization_requires_auth_and_handles_zero_denominator(
    sqlite_session_factory,
) -> None:
    app = _build_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        unauth = await client.get("/api/v1/analytics/optimization")
        assert unauth.status_code == 401

        token = await _register_and_login(client, "empty-opt@example.com")
        resp = await client.get(
            "/api/v1/analytics/optimization",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["savings"]["exact_cache_savings_usd"] == "0.00000000"
        assert data["savings"]["semantic_cache_savings_usd"] == "0.00000000"
        assert data["savings"]["semantic_cache_savings_estimated"] is True
        assert data["savings"]["routing_savings_usd"] == "0.00000000"
        assert data["savings"]["total_attributed_savings_usd"] == "0.00000000"
        assert data["savings"]["savings_data_complete"] is False

        assert data["cache_performance"]["total_requests"] == 0
        assert data["cache_performance"]["exact_cache_hit_rate"] == 0.0
        assert data["cache_performance"]["semantic_cache_hit_rate"] == 0.0
        assert data["cache_performance"]["avg_cache_latency_ms"] is None
        assert data["cache_performance"]["avg_provider_latency_ms"] is None
        assert data["provider_breakdown"] == []

        bad_days = await client.get(
            "/api/v1/analytics/optimization?days=0",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bad_days.status_code == 422


async def test_optimization_savings_separation_excludes_explicit_and_counts_provider(
    sqlite_session_factory,
) -> None:
    app = _build_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        token = await _register_and_login(client, "opt-sep@example.com")
        key_resp = await client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "opt-key"},
        )
        assert key_resp.status_code == 201
        api_key_id = uuid.UUID(key_resp.json()["id"])

        async with sqlite_session_factory() as session:

            # 1. Exact cache hit on openai
            await _seed_opt_row(
                session,
                api_key_id=api_key_id,
                model_requested="auto",
                model_used="gpt-4o-mini",
                provider_name="openai",
                routing_used=False,
                latency_ms=4,
                cache_hit=True,
                cache_type="exact",
                tokens=0,
                actual_cost=Decimal("0.00000000"),
                baseline_cost=Decimal("0.00750000"),
                legacy_savings=Decimal("0.00750000"),
                avoided_cost=Decimal("0.00045000"),
                savings_source="exact_cache",
            )
            # 2. Semantic cache hit on openai
            await _seed_opt_row(
                session,
                api_key_id=api_key_id,
                model_requested="gpt-4o-mini",
                model_used="gpt-4o-mini",
                provider_name="openai",
                routing_used=False,
                latency_ms=10,
                cache_hit=True,
                cache_type="semantic",
                tokens=0,
                actual_cost=Decimal("0.00000000"),
                baseline_cost=Decimal("0.00500000"),
                legacy_savings=Decimal("0.00500000"),
                avoided_cost=Decimal("0.00030000"),
                savings_source="semantic_cache",
            )
            # 3. Auto-routed completion on ollama
            await _seed_opt_row(
                session,
                api_key_id=api_key_id,
                model_requested="auto",
                model_used="qwen2.5:3b",
                provider_name="ollama",
                routing_used=True,
                latency_ms=80,
                cache_hit=False,
                cache_type=None,
                tokens=300,
                actual_cost=Decimal("0.00000000"),
                baseline_cost=Decimal("0.00200000"),
                legacy_savings=Decimal("0.00200000"),
                avoided_cost=Decimal("0.00200000"),
                savings_source="routing",
            )
            # 4. Explicit non-auto model selection (must NOT count as routing savings!)
            await _seed_opt_row(
                session,
                api_key_id=api_key_id,
                model_requested="gpt-4o-mini",
                model_used="gpt-4o-mini",
                provider_name="openai",
                routing_used=False,
                latency_ms=60,
                cache_hit=False,
                cache_type=None,
                tokens=200,
                actual_cost=Decimal("0.00020000"),
                baseline_cost=Decimal("0.00400000"),
                legacy_savings=Decimal("0.00380000"),
                avoided_cost=None,
                savings_source="none",
            )
            await session.commit()

        resp = await client.get(
            "/api/v1/analytics/optimization",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()

        savings = data["savings"]
        assert savings["exact_cache_savings_usd"] == "0.00045000"
        assert savings["semantic_cache_savings_usd"] == "0.00030000"
        assert savings["semantic_cache_savings_estimated"] is True
        assert savings["routing_savings_usd"] == "0.00200000"
        assert savings["total_attributed_savings_usd"] == "0.00275000"
        assert savings["total_requests"] == 4
        assert savings["attributed_requests"] == 4
        assert savings["unattributed_requests"] == 0
        assert savings["historical_unattributed_requests"] == 0
        assert savings["missing_pricing_requests"] == 0
        assert savings["savings_data_complete"] is True

        perf = data["cache_performance"]
        assert perf["total_requests"] == 4
        assert perf["exact_cache_hits"] == 1
        assert perf["semantic_cache_hits"] == 1
        assert perf["exact_cache_hit_rate"] == 0.25
        assert perf["semantic_cache_hit_rate"] == 0.25
        assert perf["avg_cache_latency_ms"] == 7.0
        assert perf["avg_provider_latency_ms"] == 70.0

        providers = {item["provider_name"]: item for item in data["provider_breakdown"]}
        assert providers["openai"]["total_requests"] == 3
        assert providers["openai"]["provider_requests"] == 1
        assert providers["openai"]["cache_hits"] == 2
        assert providers["openai"]["total_tokens"] == 200
        assert providers["openai"]["actual_cost_usd"] == "0.00020000"
        assert providers["openai"]["avoided_cost_usd"] == "0.00075000"

        assert providers["ollama"]["total_requests"] == 1
        assert providers["ollama"]["provider_requests"] == 1
        assert providers["ollama"]["cache_hits"] == 0
        assert providers["ollama"]["total_tokens"] == 300
        assert providers["ollama"]["actual_cost_usd"] == "0.00000000"
        assert providers["ollama"]["avoided_cost_usd"] == "0.00200000"

        # Existing overview endpoint stays compatible
        overview_resp = await client.get(
            "/api/v1/analytics/overview",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert overview_resp.status_code == 200
        assert overview_resp.json()["summary"]["total_requests"] == 4


async def test_historical_null_missing_pricing_isolation_and_date_filter(
    sqlite_session_factory,
) -> None:
    app = _build_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        token_a = await _register_and_login(client, "opt-a@example.com")
        token_b = await _register_and_login(client, "opt-b@example.com")
        key_a_resp = await client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"name": "a"},
        )
        key_b_resp = await client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"name": "b"},
        )
        assert key_a_resp.status_code == 201 and key_b_resp.status_code == 201
        key_a_id = uuid.UUID(key_a_resp.json()["id"])
        key_b_id = uuid.UUID(key_b_resp.json()["id"])

        async with sqlite_session_factory() as session:
            provider = LLMProvider(
                name="openai",
                provider_type="openai_compatible",
                base_url="https://api.openai.com/v1",
                api_key_env_var="OPENAI_API_KEY",
                is_active=True,
            )
            session.add(provider)
            await session.flush()

            now = datetime.now(timezone.utc)
            # Historical row (NULL provider_name, routing_used, avoided_cost_usd, savings_source)
            # Fallback to LLMProvider.name via UsageRecord.provider_id
            await _seed_opt_row(
                session,
                api_key_id=key_a_id,
                provider_name=None,
                provider_id=provider.id,
                routing_used=None,
                latency_ms=50,
                cache_hit=False,
                tokens=100,
                actual_cost=Decimal("0.00010000"),
                legacy_savings=Decimal("0.00990000"),  # Must NOT be used as avoided_cost_usd
                avoided_cost=None,
                savings_source=None,
                created_at=now,
            )
            # Missing pricing on new exact cache hit
            await _seed_opt_row(
                session,
                api_key_id=key_a_id,
                provider_name="openai",
                routing_used=False,
                latency_ms=5,
                cache_hit=True,
                cache_type="exact",
                tokens=0,
                actual_cost=Decimal("0.00000000"),
                avoided_cost=None,
                savings_source=None,
                created_at=now,
            )
            # Old row outside days=1 window
            await _seed_opt_row(
                session,
                api_key_id=key_a_id,
                provider_name="openai",
                routing_used=True,
                latency_ms=30,
                cache_hit=False,
                tokens=500,
                actual_cost=Decimal("0.00050000"),
                avoided_cost=Decimal("0.00500000"),
                savings_source="routing",
                created_at=now - timedelta(days=10),
            )
            # User B row (must stay isolated from User A)
            await _seed_opt_row(
                session,
                api_key_id=key_b_id,
                provider_name="openai",
                routing_used=True,
                latency_ms=25,
                cache_hit=False,
                tokens=900,
                actual_cost=Decimal("0.00100000"),
                avoided_cost=Decimal("0.05000000"),
                savings_source="routing",
                created_at=now,
            )
            await session.commit()

        resp_a_1d = await client.get(
            "/api/v1/analytics/optimization?days=1",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_a_1d.status_code == 200
        d1 = resp_a_1d.json()
        assert d1["savings"]["total_requests"] == 2
        assert d1["savings"]["exact_cache_savings_usd"] == "0.00000000"
        assert d1["savings"]["routing_savings_usd"] == "0.00000000"
        assert d1["savings"]["historical_unattributed_requests"] == 1
        assert d1["savings"]["missing_pricing_requests"] == 1
        assert d1["savings"]["savings_data_complete"] is False
        assert len(d1["provider_breakdown"]) == 1
        assert d1["provider_breakdown"][0]["provider_name"] == "openai"
        assert d1["provider_breakdown"][0]["avoided_cost_usd"] is None

        # 30-day window includes the 10-day-old routed request for User A, still excludes User B
        resp_a_30d = await client.get(
            "/api/v1/analytics/optimization?days=30",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_a_30d.status_code == 200
        d30 = resp_a_30d.json()
        assert d30["savings"]["total_requests"] == 3
        assert d30["savings"]["routing_savings_usd"] == "0.00500000"
        assert d30["savings"]["total_attributed_savings_usd"] == "0.00500000"
        assert d30["savings"]["savings_data_complete"] is False

        # User B sees only User B's data
        resp_b = await client.get(
            "/api/v1/analytics/optimization?days=30",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp_b.status_code == 200
        db = resp_b.json()
        assert db["savings"]["total_requests"] == 1
        assert db["savings"]["routing_savings_usd"] == "0.05000000"
        assert db["savings"]["savings_data_complete"] is True
