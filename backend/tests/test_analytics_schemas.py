from datetime import date, datetime, timezone
from decimal import Decimal
import json
import uuid

from pydantic import ValidationError
import pytest

from app.schemas.analytics import (
    AnalyticsOverviewResponse,
    AnalyticsOverviewSummary,
    DailyAnalyticsPoint,
    ModelBreakdownItem,
    RecentRequestItem,
    RecentRequestsResponse,
)


def test_overview_summary_defaults_and_decimal_serialization() -> None:
    empty = AnalyticsOverviewSummary()
    assert empty.total_requests == 0
    assert empty.cache_hits == 0
    assert empty.cache_hit_rate == 0.0
    assert empty.actual_cost_usd == Decimal("0.00000000")
    assert empty.estimated_baseline_cost_usd is None
    assert empty.estimated_savings_usd is None
    assert empty.estimated_savings_percentage is None

    populated = AnalyticsOverviewSummary(
        total_requests=10,
        cache_hits=4,
        cache_hit_rate=0.4,
        exact_cache_hits=3,
        semantic_cache_hits=1,
        provider_requests=6,
        total_tokens=1500,
        input_tokens=1000,
        output_tokens=500,
        actual_cost_usd=Decimal("0.00120000"),
        estimated_baseline_cost_usd=Decimal("0.00750000"),
        estimated_savings_usd=Decimal("0.00630000"),
        estimated_savings_percentage=Decimal("84.00"),
        average_latency_ms=42.5,
    )
    dumped = json.loads(populated.model_dump_json())
    assert dumped["actual_cost_usd"] == "0.00120000"
    assert dumped["estimated_baseline_cost_usd"] == "0.00750000"
    assert dumped["estimated_savings_usd"] == "0.00630000"
    assert dumped["estimated_savings_percentage"] == "84.00"


def test_daily_and_model_breakdown_schemas() -> None:
    day = DailyAnalyticsPoint(
        date=date(2026, 11, 20),
        total_requests=5,
        cache_hits=2,
        provider_requests=3,
        actual_cost_usd=Decimal("0.00045000"),
        estimated_savings_usd=None,
    )
    model_item = ModelBreakdownItem(
        model="gpt-4o-mini",
        total_requests=5,
        cache_hits=2,
        provider_requests=3,
        total_tokens=900,
        actual_cost_usd=Decimal("0.00045000"),
        estimated_savings_usd=Decimal("0.00200000"),
    )
    overview = AnalyticsOverviewResponse(
        summary=AnalyticsOverviewSummary(total_requests=5),
        daily_series=[day],
        model_breakdown=[model_item],
    )
    assert overview.daily_series[0].estimated_savings_usd is None
    assert overview.model_breakdown[0].model == "gpt-4o-mini"


def test_recent_request_nullable_fields_and_pagination_validation() -> None:
    failed_or_unpriced = RecentRequestItem(
        id=uuid.uuid4(),
        model_requested="gpt-4o-mini",
        model_used=None,
        status_code=502,
        latency_ms=120,
        cache_hit=False,
        cache_type=None,
        created_at=datetime.now(timezone.utc),
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        actual_cost_usd=None,
    )
    assert failed_or_unpriced.model_used is None
    assert failed_or_unpriced.actual_cost_usd is None

    semantic_hit = RecentRequestItem(
        id=uuid.uuid4(),
        model_requested="gpt-4o-mini",
        model_used="gpt-4o-mini",
        status_code=200,
        latency_ms=6,
        cache_hit=True,
        cache_type="semantic",
        created_at=datetime.now(timezone.utc),
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        actual_cost_usd=Decimal("0.00000000"),
    )
    page = RecentRequestsResponse(
        items=[failed_or_unpriced, semantic_hit],
        total=2,
        limit=20,
        offset=0,
    )
    assert len(page.items) == 2

    with pytest.raises(ValidationError):
        RecentRequestItem(
            id=uuid.uuid4(),
            model_requested="gpt-4o-mini",
            status_code=200,
            latency_ms=10,
            cache_hit=True,
            cache_type="invalid_type",  # type: ignore[arg-type]
            created_at=datetime.now(timezone.utc),
        )
