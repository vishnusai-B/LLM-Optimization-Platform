from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid

from app.models import APIRequest, CostRecord, UsageRecord
from app.services.analytics_service import (
    get_analytics_overview_summary,
    get_daily_analytics_series,
    get_model_breakdown,
)
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.request_logger import record_cache_hit, record_successful_completion
from tests.conftest import seed_test_api_key


async def _add_request(
    session,
    *,
    api_key_id: uuid.UUID,
    model_requested: str = "gpt-4o-mini",
    model_used: str | None = "gpt-4o-mini",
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
        status_code=200 if model_used is not None else 502,
        latency_ms=25,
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


async def test_complete_pricing_coverage_returns_estimates(sqlite_session_factory) -> None:
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="complete-cov@example.com"
    )
    async with sqlite_session_factory() as session:
        await _add_request(
            session,
            api_key_id=api_key.id,
            tokens=100,
            actual_cost=Decimal("0.00010000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00090000"),
        )
        await _add_request(
            session,
            api_key_id=api_key.id,
            cache_hit=True,
            cache_type="exact",
            tokens=0,
            actual_cost=Decimal("0.00000000"),
            baseline_cost=Decimal("0.00100000"),
            savings=Decimal("0.00100000"),
        )
        await session.commit()

    async with sqlite_session_factory() as session:
        summary = await get_analytics_overview_summary(session, user_id=user.id, days=30)
        assert summary.total_requests == 2
        assert summary.cache_hits == 1
        assert summary.exact_cache_hits == 1
        assert summary.total_tokens == 100
        assert summary.actual_cost_usd == Decimal("0.00010000")
        assert summary.estimated_baseline_cost_usd == Decimal("0.00200000")
        assert summary.estimated_savings_usd == Decimal("0.00190000")
        assert summary.estimated_savings_percentage == Decimal("95.00")


async def test_partial_pricing_coverage_nullifies_incomplete_estimates(
    sqlite_session_factory,
) -> None:
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="partial-cov@example.com"
    )
    now = datetime.now(timezone.utc)
    yesterday = now - timedelta(days=1)

    async with sqlite_session_factory() as session:
        # Day 1 (yesterday): complete pricing for gpt-4o-mini (2 requests)
        for _ in range(2):
            await _add_request(
                session,
                api_key_id=api_key.id,
                model_requested="gpt-4o-mini",
                model_used="gpt-4o-mini",
                tokens=100,
                actual_cost=Decimal("0.00010000"),
                baseline_cost=Decimal("0.00100000"),
                savings=Decimal("0.00090000"),
                created_at=yesterday,
            )

        # Day 2 (today): 1 priced request + 1 missing CostRecord (e.g. failed/unpriced)
        # and 1 request with actual_cost but NULL baseline/savings
        await _add_request(
            session,
            api_key_id=api_key.id,
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            tokens=50,
            actual_cost=Decimal("0.00005000"),
            baseline_cost=Decimal("0.00050000"),
            savings=Decimal("0.00045000"),
            created_at=now,
        )
        await _add_request(
            session,
            api_key_id=api_key.id,
            model_requested="custom-unpriced",
            model_used=None,
            tokens=None,
            actual_cost=None,
            baseline_cost=None,
            savings=None,
            created_at=now,
        )
        await _add_request(
            session,
            api_key_id=api_key.id,
            model_requested="gpt-4o",
            model_used="gpt-4o",
            tokens=200,
            actual_cost=Decimal("0.00020000"),
            baseline_cost=None,
            savings=None,
            created_at=now,
        )
        await session.commit()

    async with sqlite_session_factory() as session:
        summary = await get_analytics_overview_summary(session, user_id=user.id, days=30)
        assert summary.total_requests == 5
        assert summary.total_tokens == 450
        assert summary.actual_cost_usd == Decimal("0.00045000")
        assert summary.estimated_baseline_cost_usd is None
        assert summary.estimated_savings_usd is None
        assert summary.estimated_savings_percentage is None

        # Daily series: yesterday has complete coverage, today has partial coverage
        daily = await get_daily_analytics_series(session, user_id=user.id, days=30)
        assert len(daily) == 2
        assert daily[0].date == yesterday.date()
        assert daily[0].total_requests == 2
        assert daily[0].estimated_savings_usd == Decimal("0.00180000")

        assert daily[1].date == now.date()
        assert daily[1].total_requests == 3
        assert daily[1].actual_cost_usd == Decimal("0.00025000")
        assert daily[1].estimated_savings_usd is None

        # Model breakdown: gpt-4o-mini has complete coverage (3/3), others are incomplete
        models = {m.model: m for m in await get_model_breakdown(session, user_id=user.id, days=30)}
        assert models["gpt-4o-mini"].total_requests == 3
        assert models["gpt-4o-mini"].estimated_savings_usd == Decimal("0.00225000")
        assert models["gpt-4o"].actual_cost_usd == Decimal("0.00020000")
        assert models["gpt-4o"].estimated_savings_usd is None
        assert models["custom-unpriced"].actual_cost_usd == Decimal("0.00000000")
        assert models["custom-unpriced"].estimated_savings_usd is None


async def test_mixed_ollama_and_openai_analytics_preserve_baseline_and_savings(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    user, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="mixed-analytics@example.com"
    )

    # 1. Ollama live completion: 1000 in + 500 out -> actual $0, baseline $0.0075, savings $0.0075
    await record_successful_completion(
        sqlite_session_factory,
        request_id="req_mix_ollama_1",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
        latency_ms=40,
        baseline_model_name="gpt-4o",
    )
    # 2. Ollama exact cache hit -> actual $0, baseline $0.0075, savings $0.0075
    await record_cache_hit(
        sqlite_session_factory,
        request_id="req_mix_ollama_exact",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=3,
        baseline_model_name="gpt-4o",
        cache_type="exact",
    )
    # 3. Ollama semantic cache hit -> actual $0, baseline $0.0075, savings $0.0075
    await record_cache_hit(
        sqlite_session_factory,
        request_id="req_mix_ollama_sem",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=10,
        baseline_model_name="gpt-4o",
        cache_type="semantic",
    )
    # 4. OpenAI gpt-4o-mini completion: 1000 in + 500 out -> actual $0.00045, baseline $0.0075, savings $0.00705
    await record_successful_completion(
        sqlite_session_factory,
        request_id="req_mix_openai_1",
        api_key_id=api_key.id,
        provider_name="openai",
        model_requested="gpt-4o-mini",
        model_used="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
        latency_ms=120,
        baseline_model_name="gpt-4o",
    )

    async with sqlite_session_factory() as session:
        summary = await get_analytics_overview_summary(session, user_id=user.id, days=30)
        assert summary.total_requests == 4
        assert summary.cache_hits == 2
        assert summary.actual_cost_usd == Decimal("0.00045000")
        assert summary.estimated_baseline_cost_usd == Decimal("0.03000000")
        assert summary.estimated_savings_usd == Decimal("0.02955000")
        assert summary.estimated_savings_percentage == Decimal("98.50")

        daily = await get_daily_analytics_series(session, user_id=user.id, days=30)
        assert len(daily) == 1
        assert daily[0].actual_cost_usd == Decimal("0.00045000")
        assert daily[0].estimated_savings_usd == Decimal("0.02955000")

        models = {m.model: m for m in await get_model_breakdown(session, user_id=user.id, days=30)}
        assert models["qwen2.5:3b"].total_requests == 3
        assert models["qwen2.5:3b"].actual_cost_usd == Decimal("0.00000000")
        assert models["qwen2.5:3b"].estimated_savings_usd == Decimal("0.02250000")
        assert models["gpt-4o-mini"].total_requests == 1
        assert models["gpt-4o-mini"].actual_cost_usd == Decimal("0.00045000")
        assert models["gpt-4o-mini"].estimated_savings_usd == Decimal("0.00705000")
