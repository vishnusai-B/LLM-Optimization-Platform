from decimal import Decimal
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import AsyncMock

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord
from app.providers.base import ProviderCompletionResponse
from app.services.exact_cache_service import (
    build_exact_cache_key,
    store_exact_cached_completion,
)
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.redis_service import RedisService
from app.services.request_logger import (
    record_cache_hit,
    record_failed_request,
    record_successful_completion,
)
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def test_cost_record_and_api_request_schema_and_migration_0008() -> None:
    cost_cols = set(CostRecord.__table__.columns.keys())
    assert {"avoided_cost_usd", "savings_source"}.issubset(cost_cols)
    cost_constraints = {c.name for c in CostRecord.__table__.constraints if c.name}
    assert "ck_cost_avoided_nonneg" in cost_constraints
    assert "ck_cost_savings_source" in cost_constraints

    req_cols = set(APIRequest.__table__.columns.keys())
    assert {"provider_name", "routing_used"}.issubset(req_cols)

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0008_savings_attribution"

    migration_0008_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "0008_savings_attribution.py"
    )
    spec = spec_from_file_location("migration_0008", migration_0008_path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "0008_savings_attribution"
    assert mod.down_revision == "0007_budget_alerts"
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)


async def test_exact_cache_hit_telemetry_resolves_avoided_model_and_missing_pricing(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)

    # 1. Cached gpt-4o-mini response: avoided_cost_usd must use gpt-4o-mini rates,
    # NOT the gpt-4o baseline rate, while CostRecord.savings_usd stays backward compatible.
    calc = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_exact_mini",
        provider_name="openai",
        model_requested="gpt-4o-mini",
        model_used="gpt-4o-mini",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=4,
        baseline_model_name="gpt-4o",
        cache_type="exact",
    )
    assert calc.actual_cost_usd == Decimal("0.00000000")
    assert calc.baseline_cost_usd == Decimal("0.00750000")
    assert calc.savings_usd == Decimal("0.00750000")
    assert calc.avoided_cost_usd == Decimal("0.00045000")
    assert calc.savings_source == "exact_cache"

    # 2. Missing pricing for avoided model -> avoided_cost_usd=None, savings_source=None
    calc_missing = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_exact_unknown",
        provider_name="openai",
        model_requested="unknown-model-x",
        model_used="unknown-model-x",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=3,
        baseline_model_name="gpt-4o",
        cache_type="exact",
    )
    assert calc_missing.avoided_cost_usd is None
    assert calc_missing.savings_source is None
    # Existing baseline/savings_usd behavior preserved
    assert calc_missing.savings_usd == Decimal("0.00750000")

    async with sqlite_session_factory() as session:
        rows = (
            await session.execute(
                select(APIRequest, CostRecord)
                .join(CostRecord, CostRecord.api_request_id == APIRequest.id)
                .order_by(APIRequest.request_id.asc())
            )
        ).all()
        by_req = {req.request_id: (req, cost) for req, cost in rows}

        req_mini, cost_mini = by_req["req_exact_mini"]
        assert req_mini.provider_name == "openai"
        assert req_mini.routing_used is False
        assert cost_mini.avoided_cost_usd == Decimal("0.00045000")
        assert cost_mini.savings_source == "exact_cache"

        req_unk, cost_unk = by_req["req_exact_unknown"]
        assert req_unk.provider_name == "openai"
        assert req_unk.routing_used is False
        assert cost_unk.avoided_cost_usd is None
        assert cost_unk.savings_source is None


async def test_semantic_cache_hit_telemetry_and_precision(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)

    # Sub-cent precision: 1 input token on gpt-4o-mini = $0.00000015
    calc = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_sem_mini",
        provider_name="openai",
        model_requested="auto",
        model_used="gpt-4o-mini",
        cached_input_tokens=1,
        cached_output_tokens=0,
        latency_ms=12,
        baseline_model_name="gpt-4o",
        cache_type="semantic",
    )
    assert calc.avoided_cost_usd == Decimal("0.00000015")
    assert calc.savings_source == "semantic_cache"

    # Missing pricing -> NULL avoided_cost_usd and NULL savings_source
    calc_missing = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_sem_unknown",
        provider_name="unknown-provider",
        model_requested="custom-model",
        model_used="custom-model",
        cached_input_tokens=100,
        cached_output_tokens=50,
        latency_ms=11,
        baseline_model_name="gpt-4o",
        cache_type="semantic",
    )
    assert calc_missing.avoided_cost_usd is None
    assert calc_missing.savings_source is None

    async with sqlite_session_factory() as session:
        req = (
            await session.execute(
                select(APIRequest).where(APIRequest.request_id == "req_sem_mini")
            )
        ).scalar_one()
        assert req.provider_name == "openai"
        # Cache hits must never be attributed to routing even when model_requested == "auto"
        assert req.routing_used is False


async def test_routing_vs_explicit_and_failed_request_telemetry(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)

    # 1. Auto-routed completion -> routing_used=True, savings_source="routing"
    routed_calc = await record_successful_completion(
        sqlite_session_factory,
        request_id="req_routed_mini",
        provider_name="openai",
        model_requested="auto",
        model_used="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
        latency_ms=45,
        baseline_model_name="gpt-4o",
        routing_used=True,
    )
    assert routed_calc is not None
    assert routed_calc.actual_cost_usd == Decimal("0.00045000")
    assert routed_calc.baseline_cost_usd == Decimal("0.00750000")
    assert routed_calc.savings_usd == Decimal("0.00705000")
    assert routed_calc.avoided_cost_usd == Decimal("0.00705000")
    assert routed_calc.savings_source == "routing"

    # 2. Explicit non-auto model selection -> routing_used=False, savings_source="none",
    # avoided_cost_usd=None, while CostRecord.savings_usd stays backward compatible.
    explicit_calc = await record_successful_completion(
        sqlite_session_factory,
        request_id="req_explicit_mini",
        provider_name="openai",
        model_requested="gpt-4o-mini",
        model_used="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
        latency_ms=40,
        baseline_model_name="gpt-4o",
        routing_used=False,
    )
    assert explicit_calc is not None
    assert explicit_calc.savings_usd == Decimal("0.00705000")
    assert explicit_calc.avoided_cost_usd is None
    assert explicit_calc.savings_source == "none"

    # 3. Failed request -> routing_used=None, provider_name=None, no CostRecord
    await record_failed_request(
        sqlite_session_factory,
        request_id="req_failed_auto",
        model_requested="auto",
        status_code=502,
        latency_ms=25,
    )

    # 4. Historical NULL values remain valid
    async with sqlite_session_factory() as session:
        hist_req = APIRequest(
            request_id="req_historical",
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=10,
        )
        session.add(hist_req)
        await session.flush()
        hist_cost = CostRecord(
            api_request_id=hist_req.id,
            actual_cost_usd=Decimal("0.00045000"),
            baseline_cost_usd=Decimal("0.00750000"),
            savings_usd=Decimal("0.00705000"),
        )
        session.add(hist_cost)
        await session.commit()
        await session.refresh(hist_req)
        await session.refresh(hist_cost)
        assert hist_req.provider_name is None
        assert hist_req.routing_used is None
        assert hist_cost.avoided_cost_usd is None
        assert hist_cost.savings_source is None


async def test_chat_endpoint_sets_routing_used_without_double_counting(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    user, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    user_id = user.id
    fake_redis = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]

    settings = Settings(
        app_env="test",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-dummy"),
        routing_enabled=True,
        routing_prefer_local=False,
        cache_enabled=True,
        semantic_cache_enabled=False,
        default_baseline_model="gpt-4o",
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.redis_service = fake_redis
    app.state.http_client = httpx.AsyncClient()

    fake_adapter = AsyncMock()
    fake_adapter.provider_name = "openai"
    fake_adapter.chat_completion = AsyncMock(
        return_value=ProviderCompletionResponse(
            provider_name="openai",
            model_name="gpt-4o-mini",
            content="routed reply",
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            finish_reason="stop",
        )
    )
    monkeypatch.setattr(
        "app.api.chat._build_adapter_for_provider",
        lambda *args, **kwargs: fake_adapter,
    )

    body = ChatCompletionRequest(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[ChatMessage(role="user", content="hello routing")],
    )
    cache_key = build_exact_cache_key(user_id, body)
    await store_exact_cached_completion(
        fake_redis,
        cache_key,
        ProviderCompletionResponse(
            provider_name="openai",
            model_name="gpt-4o-mini",
            content="cached reply",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            finish_reason="stop",
        ),
        ttl_seconds=60,
    )

    async with await create_test_client(app) as client:
        # 1. Auto request hitting exact cache -> exact_cache, routing_used=False
        resp_cache = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "auto",
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello routing"}],
            },
        )
        assert resp_cache.status_code == 200

        # 2. Auto request missing cache -> routing, routing_used=True
        resp_routed = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "auto",
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "fresh uncached prompt"}],
            },
        )
        assert resp_routed.status_code == 200

    async with sqlite_session_factory() as session:
        rows = (
            await session.execute(
                select(APIRequest, CostRecord)
                .join(CostRecord, CostRecord.api_request_id == APIRequest.id)
                .order_by(APIRequest.created_at.asc(), APIRequest.id.asc())
            )
        ).all()
        assert len(rows) == 2

        req_cache, cost_cache = rows[0]
        assert req_cache.cache_hit is True
        assert req_cache.routing_used is False
        assert req_cache.provider_name == "openai"
        assert cost_cache.savings_source == "exact_cache"
        assert cost_cache.avoided_cost_usd == Decimal("0.00004500")

        req_routed, cost_routed = rows[1]
        assert req_routed.cache_hit is False
        assert req_routed.routing_used is True
        assert req_routed.provider_name == "openai"
        assert cost_routed.savings_source == "routing"
        assert cost_routed.avoided_cost_usd == Decimal("0.00705000")
