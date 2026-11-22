from datetime import date as dt_date, datetime
from decimal import Decimal
from typing import Annotated, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

FixedUsd = Annotated[Decimal, PlainSerializer(lambda v: f"{v:.8f}", return_type=str)]


class AnalyticsOverviewSummary(BaseModel):
    """Aggregated request, cache, token, and estimated cost metrics for a user."""

    total_requests: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    exact_cache_hits: int = Field(default=0, ge=0)
    semantic_cache_hits: int = Field(default=0, ge=0)
    provider_requests: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    actual_cost_usd: Decimal = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    estimated_baseline_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    estimated_savings_usd: Decimal | None = Field(default=None)
    estimated_savings_percentage: Decimal | None = Field(default=None)
    average_latency_ms: float = Field(default=0.0, ge=0.0)


class DailyAnalyticsPoint(BaseModel):
    """Single-day aggregate of requests, cache hits, actual cost, and estimated savings."""

    date: dt_date
    total_requests: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    provider_requests: int = Field(default=0, ge=0)
    actual_cost_usd: Decimal = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    estimated_savings_usd: Decimal | None = Field(default=None)


class ModelBreakdownItem(BaseModel):
    """Per-model aggregate of requests, cache hits, tokens, and costs."""

    model: str
    total_requests: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    provider_requests: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    actual_cost_usd: Decimal = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    estimated_savings_usd: Decimal | None = Field(default=None)


class AnalyticsOverviewResponse(BaseModel):
    """Combined analytics overview payload for the dashboard."""

    summary: AnalyticsOverviewSummary
    daily_series: list[DailyAnalyticsPoint] = Field(default_factory=list)
    model_breakdown: list[ModelBreakdownItem] = Field(default_factory=list)


class RecentRequestItem(BaseModel):
    """Single request telemetry row with optional usage and cost fields."""

    id: uuid.UUID
    model_requested: str
    model_used: str | None = None
    status_code: int
    latency_ms: int = Field(ge=0)
    cache_hit: bool = False
    cache_type: Literal["exact", "semantic"] | None = None
    created_at: datetime
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    actual_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))


class RecentRequestsResponse(BaseModel):
    """Paginated recent request telemetry response."""

    items: list[RecentRequestItem] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class QuotaWindowStatus(BaseModel):
    """Spend quota status for a single UTC calendar window."""

    limit_usd: FixedUsd | None = Field(default=None, ge=Decimal("0"))
    spent_usd: FixedUsd = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    remaining_usd: FixedUsd | None = Field(default=None, ge=Decimal("0"))
    resets_at: datetime


class APIKeyQuotaItem(BaseModel):
    """Safe per-API-key daily spend summary (never exposes hashes or raw keys)."""

    id: uuid.UUID
    name: str
    key_prefix: str
    daily_spent_usd: FixedUsd = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    daily_remaining_usd: FixedUsd | None = Field(default=None, ge=Decimal("0"))


class QuotaStatusResponse(BaseModel):
    """Authenticated user's read-only spend quota status."""

    quota_enabled: bool
    currency: str = "USD"
    daily_user: QuotaWindowStatus
    monthly_user: QuotaWindowStatus
    daily_api_key_limit_usd: FixedUsd | None = Field(default=None, ge=Decimal("0"))
    api_keys: list[APIKeyQuotaItem] = Field(default_factory=list)


class BudgetAlertItem(BaseModel):
    """User-scoped persisted budget threshold alert."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    scope: Literal["daily_user", "monthly_user"]
    period_key: str
    threshold_pct: int
    severity: Literal["info", "warning", "critical"]
    spent_usd: FixedUsd
    limit_usd: FixedUsd
    acknowledged_at: datetime | None = None
    created_at: datetime


class BudgetAlertsResponse(BaseModel):
    """List of budget alerts belonging to the authenticated user."""

    items: list[BudgetAlertItem] = Field(default_factory=list)


class OptimizationSavingsSummary(BaseModel):
    """Separated savings attribution and coverage metadata for a user."""

    exact_cache_savings_usd: FixedUsd = Field(
        default=Decimal("0.00000000"), ge=Decimal("0")
    )
    semantic_cache_savings_usd: FixedUsd = Field(
        default=Decimal("0.00000000"), ge=Decimal("0")
    )
    semantic_cache_savings_estimated: bool = True
    routing_savings_usd: FixedUsd = Field(
        default=Decimal("0.00000000"), ge=Decimal("0")
    )
    total_attributed_savings_usd: FixedUsd = Field(
        default=Decimal("0.00000000"), ge=Decimal("0")
    )
    total_requests: int = Field(default=0, ge=0)
    attributed_requests: int = Field(default=0, ge=0)
    unattributed_requests: int = Field(default=0, ge=0)
    historical_unattributed_requests: int = Field(default=0, ge=0)
    missing_pricing_requests: int = Field(default=0, ge=0)
    savings_data_complete: bool = False


class OptimizationCachePerformance(BaseModel):
    """Cache hit-rate split and latency comparison metrics."""

    total_requests: int = Field(default=0, ge=0)
    exact_cache_hits: int = Field(default=0, ge=0)
    semantic_cache_hits: int = Field(default=0, ge=0)
    exact_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_cache_latency_ms: float | None = Field(default=None, ge=0.0)
    avg_provider_latency_ms: float | None = Field(default=None, ge=0.0)


class ProviderBreakdownItem(BaseModel):
    """Per-provider aggregate of requests, cache hits, tokens, spend, and avoided cost."""

    provider_name: str
    total_requests: int = Field(default=0, ge=0)
    provider_requests: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    actual_cost_usd: FixedUsd = Field(default=Decimal("0.00000000"), ge=Decimal("0"))
    avoided_cost_usd: FixedUsd | None = Field(default=None, ge=Decimal("0"))


class OptimizationAnalyticsResponse(BaseModel):
    """Authenticated optimization analytics payload with separated savings attribution."""

    savings: OptimizationSavingsSummary
    cache_performance: OptimizationCachePerformance
    provider_breakdown: list[ProviderBreakdownItem] = Field(default_factory=list)
