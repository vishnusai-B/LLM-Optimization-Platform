from datetime import date as dt_date, datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import logging
import uuid

from sqlalchemy import and_, case, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import APIKey, APIRequest, CostRecord, LLMProvider, UsageRecord
from app.schemas.analytics import (
    AnalyticsOverviewResponse,
    AnalyticsOverviewSummary,
    DailyAnalyticsPoint,
    ModelBreakdownItem,
    OptimizationAnalyticsResponse,
    OptimizationCachePerformance,
    OptimizationSavingsSummary,
    ProviderBreakdownItem,
    RecentRequestItem,
    RecentRequestsResponse,
)

logger = logging.getLogger(__name__)

_COST_QUANT = Decimal("0.00000001")
_PCT_QUANT = Decimal("0.01")
_ZERO_COST = Decimal("0.00000000")


def _to_decimal(value: object, *, quant: Decimal = _COST_QUANT) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP)


def _resolve_date_bounds(days: int) -> tuple[datetime, datetime]:
    """Return half-open [start_dt, end_dt_exclusive) UTC bounds for the last `days` UTC days."""
    bounded_days = max(1, min(days, 90))
    today_utc = datetime.now(timezone.utc).date()
    start_date = today_utc - timedelta(days=bounded_days - 1)
    start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
    end_dt_exclusive = datetime.combine(
        today_utc + timedelta(days=1), time.min, tzinfo=timezone.utc
    )
    return start_dt, end_dt_exclusive


def _user_scoped_filters(
    *,
    user_id: uuid.UUID,
    start_dt: datetime,
    end_dt_exclusive: datetime,
) -> tuple[object, ...]:
    return (
        APIKey.user_id == user_id,
        APIRequest.created_at >= start_dt,
        APIRequest.created_at < end_dt_exclusive,
    )


async def get_analytics_overview_summary(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    days: int = 30,
) -> AnalyticsOverviewSummary:
    """Return user-scoped aggregate request, cache, token, and cost metrics."""
    start_dt, end_dt_exclusive = _resolve_date_bounds(days)
    filters = _user_scoped_filters(
        user_id=user_id, start_dt=start_dt, end_dt_exclusive=end_dt_exclusive
    )

    stmt = (
        select(
            func.count(APIRequest.id).label("total_requests"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(True), 1), else_=0)), 0
            ).label("cache_hits"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.cache_hit.is_(True),
                                APIRequest.cache_type == "exact",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("exact_cache_hits"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.cache_hit.is_(True),
                                APIRequest.cache_type == "semantic",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("semantic_cache_hits"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(False), 1), else_=0)), 0
            ).label("provider_requests"),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0).label("total_tokens"),
            func.coalesce(func.sum(UsageRecord.input_tokens), 0).label("input_tokens"),
            func.coalesce(func.sum(UsageRecord.output_tokens), 0).label("output_tokens"),
            func.coalesce(func.sum(CostRecord.actual_cost_usd), 0).label("actual_cost_usd"),
            # Keep baseline and savings nullable when any request lacks pricing coverage.
            func.sum(CostRecord.baseline_cost_usd).label("estimated_baseline_cost_usd"),
            func.sum(CostRecord.savings_usd).label("estimated_savings_usd"),
            func.count(CostRecord.baseline_cost_usd).label("baseline_priced_count"),
            func.count(CostRecord.savings_usd).label("savings_priced_count"),
            func.coalesce(func.avg(APIRequest.latency_ms), 0.0).label("average_latency_ms"),
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(UsageRecord, UsageRecord.api_request_id == APIRequest.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
    )

    try:
        row = (await session.execute(stmt)).one()
    except SQLAlchemyError as exc:
        logger.warning("Analytics overview summary query failed: err=%s", type(exc).__name__)
        raise

    total_requests = int(row.total_requests or 0)
    cache_hits = int(row.cache_hits or 0)
    cache_hit_rate = (cache_hits / total_requests) if total_requests > 0 else 0.0

    actual_cost = _to_decimal(row.actual_cost_usd) or _ZERO_COST
    baseline_complete = (
        total_requests > 0 and int(row.baseline_priced_count or 0) == total_requests
    )
    savings_complete = (
        total_requests > 0 and int(row.savings_priced_count or 0) == total_requests
    )
    estimated_baseline = (
        _to_decimal(row.estimated_baseline_cost_usd) if baseline_complete else None
    )
    estimated_savings = (
        _to_decimal(row.estimated_savings_usd) if savings_complete else None
    )
    estimated_savings_pct: Decimal | None = None
    if (
        estimated_baseline is not None
        and estimated_savings is not None
        and estimated_baseline > Decimal("0")
    ):
        estimated_savings_pct = (
            (estimated_savings / estimated_baseline) * Decimal("100")
        ).quantize(_PCT_QUANT, rounding=ROUND_HALF_UP)

    return AnalyticsOverviewSummary(
        total_requests=total_requests,
        cache_hits=cache_hits,
        cache_hit_rate=cache_hit_rate,
        exact_cache_hits=int(row.exact_cache_hits or 0),
        semantic_cache_hits=int(row.semantic_cache_hits or 0),
        provider_requests=int(row.provider_requests or 0),
        total_tokens=int(row.total_tokens or 0),
        input_tokens=int(row.input_tokens or 0),
        output_tokens=int(row.output_tokens or 0),
        actual_cost_usd=actual_cost,
        estimated_baseline_cost_usd=estimated_baseline,
        estimated_savings_usd=estimated_savings,
        estimated_savings_percentage=estimated_savings_pct,
        average_latency_ms=float(row.average_latency_ms or 0.0),
    )


async def get_daily_analytics_series(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    days: int = 30,
) -> list[DailyAnalyticsPoint]:
    """Return user-scoped daily request and cost aggregates ordered ascending by UTC date."""
    start_dt, end_dt_exclusive = _resolve_date_bounds(days)
    filters = _user_scoped_filters(
        user_id=user_id, start_dt=start_dt, end_dt_exclusive=end_dt_exclusive
    )

    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "postgresql":
        day_expr = func.date(func.timezone("UTC", APIRequest.created_at))
    else:
        day_expr = func.date(APIRequest.created_at)

    stmt = (
        select(
            day_expr.label("day"),
            func.count(APIRequest.id).label("total_requests"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(True), 1), else_=0)), 0
            ).label("cache_hits"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(False), 1), else_=0)), 0
            ).label("provider_requests"),
            func.coalesce(func.sum(CostRecord.actual_cost_usd), 0).label("actual_cost_usd"),
            func.sum(CostRecord.savings_usd).label("estimated_savings_usd"),
            func.count(CostRecord.savings_usd).label("savings_priced_count"),
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
        .group_by(day_expr)
        .order_by(day_expr.asc())
    )

    try:
        rows = (await session.execute(stmt)).all()
    except SQLAlchemyError as exc:
        logger.warning("Daily analytics query failed: err=%s", type(exc).__name__)
        raise

    points: list[DailyAnalyticsPoint] = []
    for row in rows:
        parsed_date = (
            dt_date.fromisoformat(row.day) if isinstance(row.day, str) else row.day
        )
        day_total = int(row.total_requests or 0)
        day_savings = (
            _to_decimal(row.estimated_savings_usd)
            if day_total > 0 and int(row.savings_priced_count or 0) == day_total
            else None
        )
        points.append(
            DailyAnalyticsPoint(
                date=parsed_date,
                total_requests=day_total,
                cache_hits=int(row.cache_hits or 0),
                provider_requests=int(row.provider_requests or 0),
                actual_cost_usd=_to_decimal(row.actual_cost_usd) or _ZERO_COST,
                estimated_savings_usd=day_savings,
            )
        )
    return points


async def get_model_breakdown(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    days: int = 30,
) -> list[ModelBreakdownItem]:
    """Return per-model request, cache, token, and cost breakdown for a user.

    Model selection rule: prefers `APIRequest.model_used` (the resolved model
    returned by the provider or cache) and falls back to `APIRequest.model_requested`
    for failed requests where `model_used` is NULL.
    """
    start_dt, end_dt_exclusive = _resolve_date_bounds(days)
    filters = _user_scoped_filters(
        user_id=user_id, start_dt=start_dt, end_dt_exclusive=end_dt_exclusive
    )
    model_expr = func.coalesce(APIRequest.model_used, APIRequest.model_requested)
    total_requests_expr = func.count(APIRequest.id)

    stmt = (
        select(
            model_expr.label("model"),
            total_requests_expr.label("total_requests"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(True), 1), else_=0)), 0
            ).label("cache_hits"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(False), 1), else_=0)), 0
            ).label("provider_requests"),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0).label("total_tokens"),
            func.coalesce(func.sum(CostRecord.actual_cost_usd), 0).label("actual_cost_usd"),
            func.sum(CostRecord.savings_usd).label("estimated_savings_usd"),
            func.count(CostRecord.savings_usd).label("savings_priced_count"),
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(UsageRecord, UsageRecord.api_request_id == APIRequest.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
        .group_by(model_expr)
        .order_by(total_requests_expr.desc(), model_expr.asc())
    )

    try:
        rows = (await session.execute(stmt)).all()
    except SQLAlchemyError as exc:
        logger.warning("Model breakdown query failed: err=%s", type(exc).__name__)
        raise

    results: list[ModelBreakdownItem] = []
    for row in rows:
        model_total = int(row.total_requests or 0)
        model_savings = (
            _to_decimal(row.estimated_savings_usd)
            if model_total > 0 and int(row.savings_priced_count or 0) == model_total
            else None
        )
        results.append(
            ModelBreakdownItem(
                model=str(row.model),
                total_requests=model_total,
                cache_hits=int(row.cache_hits or 0),
                provider_requests=int(row.provider_requests or 0),
                total_tokens=int(row.total_tokens or 0),
                actual_cost_usd=_to_decimal(row.actual_cost_usd) or _ZERO_COST,
                estimated_savings_usd=model_savings,
            )
        )
    return results


async def get_analytics_overview(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    days: int = 30,
) -> AnalyticsOverviewResponse:
    """Return combined overview summary, daily series, and model breakdown for a user."""
    summary = await get_analytics_overview_summary(session, user_id=user_id, days=days)
    daily_series = await get_daily_analytics_series(session, user_id=user_id, days=days)
    model_breakdown = await get_model_breakdown(session, user_id=user_id, days=days)
    return AnalyticsOverviewResponse(
        summary=summary,
        daily_series=daily_series,
        model_breakdown=model_breakdown,
    )


async def get_recent_requests(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
    days: int = 30,
) -> RecentRequestsResponse:
    """Return paginated recent request telemetry for a user, ordered newest first."""
    bounded_limit = max(1, min(limit, 100))
    bounded_offset = max(0, offset)
    start_dt, end_dt_exclusive = _resolve_date_bounds(days)
    filters = _user_scoped_filters(
        user_id=user_id, start_dt=start_dt, end_dt_exclusive=end_dt_exclusive
    )

    count_stmt = (
        select(func.count(APIRequest.id))
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .where(*filters)
    )

    items_stmt = (
        select(
            APIRequest.id,
            APIRequest.model_requested,
            APIRequest.model_used,
            APIRequest.status_code,
            APIRequest.latency_ms,
            APIRequest.cache_hit,
            APIRequest.cache_type,
            APIRequest.created_at,
            UsageRecord.input_tokens,
            UsageRecord.output_tokens,
            UsageRecord.total_tokens,
            CostRecord.actual_cost_usd,
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(UsageRecord, UsageRecord.api_request_id == APIRequest.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
        .order_by(APIRequest.created_at.desc(), APIRequest.id.desc())
        .limit(bounded_limit)
        .offset(bounded_offset)
    )

    try:
        total = int((await session.execute(count_stmt)).scalar_one() or 0)
        rows = (await session.execute(items_stmt)).all()
    except SQLAlchemyError as exc:
        logger.warning("Recent requests query failed: err=%s", type(exc).__name__)
        raise

    items = [
        RecentRequestItem(
            id=row.id,
            model_requested=row.model_requested,
            model_used=row.model_used,
            status_code=row.status_code,
            latency_ms=row.latency_ms,
            cache_hit=row.cache_hit,
            cache_type=row.cache_type if row.cache_type in ("exact", "semantic") else None,
            created_at=row.created_at,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            total_tokens=row.total_tokens,
            actual_cost_usd=_to_decimal(row.actual_cost_usd),
        )
        for row in rows
    ]

    return RecentRequestsResponse(
        items=items,
        total=total,
        limit=bounded_limit,
        offset=bounded_offset,
    )


async def get_optimization_analytics(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    days: int = 30,
) -> OptimizationAnalyticsResponse:
    """Return separated savings attribution, cache performance, and provider breakdown."""
    start_dt, end_dt_exclusive = _resolve_date_bounds(days)
    filters = _user_scoped_filters(
        user_id=user_id, start_dt=start_dt, end_dt_exclusive=end_dt_exclusive
    )

    summary_stmt = (
        select(
            func.count(APIRequest.id).label("total_requests"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.cache_hit.is_(True),
                                APIRequest.cache_type == "exact",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("exact_cache_hits"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.cache_hit.is_(True),
                                APIRequest.cache_type == "semantic",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("semantic_cache_hits"),
            func.coalesce(
                func.sum(
                    case(
                        (CostRecord.savings_source == "exact_cache", CostRecord.avoided_cost_usd),
                        else_=Decimal("0"),
                    )
                ),
                0,
            ).label("exact_cache_savings_usd"),
            func.coalesce(
                func.sum(
                    case(
                        (CostRecord.savings_source == "semantic_cache", CostRecord.avoided_cost_usd),
                        else_=Decimal("0"),
                    )
                ),
                0,
            ).label("semantic_cache_savings_usd"),
            func.coalesce(
                func.sum(
                    case(
                        (CostRecord.savings_source == "routing", CostRecord.avoided_cost_usd),
                        else_=Decimal("0"),
                    )
                ),
                0,
            ).label("routing_savings_usd"),
            func.coalesce(
                func.sum(case((CostRecord.savings_source.is_not(None), 1), else_=0)), 0
            ).label("attributed_requests"),
            func.coalesce(
                func.sum(case((CostRecord.savings_source.is_(None), 1), else_=0)), 0
            ).label("unattributed_requests"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.status_code == 200,
                                APIRequest.routing_used.is_(None),
                                CostRecord.savings_source.is_(None),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("historical_unattributed_requests"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                APIRequest.status_code == 200,
                                CostRecord.id.is_(None),
                            ),
                            1,
                        ),
                        (
                            and_(
                                APIRequest.status_code == 200,
                                CostRecord.savings_source.is_(None),
                                APIRequest.routing_used.is_not(None),
                            ),
                            1,
                        ),
                        (
                            and_(
                                APIRequest.status_code == 200,
                                CostRecord.savings_source == "routing",
                                CostRecord.avoided_cost_usd.is_(None),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("missing_pricing_requests"),
            func.coalesce(
                func.sum(case((APIRequest.status_code == 200, 1), else_=0)), 0
            ).label("successful_requests"),
            func.avg(
                case((APIRequest.cache_hit.is_(True), APIRequest.latency_ms), else_=None)
            ).label("avg_cache_latency_ms"),
            func.avg(
                case(
                    (
                        and_(
                            APIRequest.cache_hit.is_(False),
                            APIRequest.status_code == 200,
                        ),
                        APIRequest.latency_ms,
                    ),
                    else_=None,
                )
            ).label("avg_provider_latency_ms"),
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
    )

    provider_expr = func.coalesce(APIRequest.provider_name, LLMProvider.name, "unknown")
    provider_total_expr = func.count(APIRequest.id)
    provider_stmt = (
        select(
            provider_expr.label("provider_name"),
            provider_total_expr.label("total_requests"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(False), 1), else_=0)), 0
            ).label("provider_requests"),
            func.coalesce(
                func.sum(case((APIRequest.cache_hit.is_(True), 1), else_=0)), 0
            ).label("cache_hits"),
            func.coalesce(
                func.sum(
                    case(
                        (APIRequest.cache_hit.is_(False), UsageRecord.total_tokens),
                        else_=0,
                    )
                ),
                0,
            ).label("total_tokens"),
            func.coalesce(func.sum(CostRecord.actual_cost_usd), 0).label("actual_cost_usd"),
            func.sum(CostRecord.avoided_cost_usd).label("avoided_cost_usd"),
            func.count(CostRecord.avoided_cost_usd).label("avoided_priced_count"),
        )
        .select_from(APIRequest)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .outerjoin(UsageRecord, UsageRecord.api_request_id == APIRequest.id)
        .outerjoin(LLMProvider, UsageRecord.provider_id == LLMProvider.id)
        .outerjoin(CostRecord, CostRecord.api_request_id == APIRequest.id)
        .where(*filters)
        .group_by(provider_expr)
        .order_by(provider_total_expr.desc(), provider_expr.asc())
    )

    try:
        summary_row = (await session.execute(summary_stmt)).one()
        provider_rows = (await session.execute(provider_stmt)).all()
    except SQLAlchemyError as exc:
        logger.warning("Optimization analytics query failed: err=%s", type(exc).__name__)
        raise

    total_requests = int(summary_row.total_requests or 0)
    exact_hits = int(summary_row.exact_cache_hits or 0)
    semantic_hits = int(summary_row.semantic_cache_hits or 0)
    exact_rate = (exact_hits / total_requests) if total_requests > 0 else 0.0
    semantic_rate = (semantic_hits / total_requests) if total_requests > 0 else 0.0

    exact_savings = _to_decimal(summary_row.exact_cache_savings_usd) or _ZERO_COST
    semantic_savings = _to_decimal(summary_row.semantic_cache_savings_usd) or _ZERO_COST
    routing_savings = _to_decimal(summary_row.routing_savings_usd) or _ZERO_COST
    total_attributed = (exact_savings + semantic_savings + routing_savings).quantize(
        _COST_QUANT, rounding=ROUND_HALF_UP
    )

    successful_requests = int(summary_row.successful_requests or 0)
    historical_unattributed = int(summary_row.historical_unattributed_requests or 0)
    missing_pricing = int(summary_row.missing_pricing_requests or 0)
    savings_complete = (
        successful_requests > 0
        and historical_unattributed == 0
        and missing_pricing == 0
    )

    avg_cache_latency = (
        float(summary_row.avg_cache_latency_ms)
        if summary_row.avg_cache_latency_ms is not None
        else None
    )
    avg_provider_latency = (
        float(summary_row.avg_provider_latency_ms)
        if summary_row.avg_provider_latency_ms is not None
        else None
    )

    provider_breakdown = [
        ProviderBreakdownItem(
            provider_name=str(row.provider_name),
            total_requests=int(row.total_requests or 0),
            provider_requests=int(row.provider_requests or 0),
            cache_hits=int(row.cache_hits or 0),
            total_tokens=int(row.total_tokens or 0),
            actual_cost_usd=_to_decimal(row.actual_cost_usd) or _ZERO_COST,
            avoided_cost_usd=(
                _to_decimal(row.avoided_cost_usd)
                if int(row.avoided_priced_count or 0) > 0
                else None
            ),
        )
        for row in provider_rows
    ]

    return OptimizationAnalyticsResponse(
        savings=OptimizationSavingsSummary(
            exact_cache_savings_usd=exact_savings,
            semantic_cache_savings_usd=semantic_savings,
            semantic_cache_savings_estimated=True,
            routing_savings_usd=routing_savings,
            total_attributed_savings_usd=total_attributed,
            total_requests=total_requests,
            attributed_requests=int(summary_row.attributed_requests or 0),
            unattributed_requests=int(summary_row.unattributed_requests or 0),
            historical_unattributed_requests=historical_unattributed,
            missing_pricing_requests=missing_pricing,
            savings_data_complete=savings_complete,
        ),
        cache_performance=OptimizationCachePerformance(
            total_requests=total_requests,
            exact_cache_hits=exact_hits,
            semantic_cache_hits=semantic_hits,
            exact_cache_hit_rate=exact_rate,
            semantic_cache_hit_rate=semantic_rate,
            avg_cache_latency_ms=avg_cache_latency,
            avg_provider_latency_ms=avg_provider_latency,
        ),
        provider_breakdown=provider_breakdown,
    )
