from typing import Literal
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.core.config import Settings
from app.database.session import get_db_session
from app.models import User
from app.schemas.analytics import (
    AnalyticsOverviewResponse,
    BudgetAlertItem,
    BudgetAlertsResponse,
    OptimizationAnalyticsResponse,
    QuotaStatusResponse,
    RecentRequestsResponse,
)
from app.services.alert_service import (
    acknowledge_user_budget_alert,
    list_user_budget_alerts,
)
from app.services.analytics_service import (
    get_analytics_overview,
    get_optimization_analytics,
    get_recent_requests,
)
from app.services.quota_service import get_user_quota_status

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse)
async def get_overview(
    days: int = Query(default=30, ge=1, le=90),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> AnalyticsOverviewResponse:
    """Return user-scoped analytics summary, daily time series, and model breakdown."""
    return await get_analytics_overview(
        db,
        user_id=current_user.id,
        days=days,
    )


@router.get("/optimization", response_model=OptimizationAnalyticsResponse)
async def get_optimization(
    days: int = Query(default=30, ge=1, le=90),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> OptimizationAnalyticsResponse:
    """Return user-scoped optimization savings attribution, cache performance, and provider breakdown."""
    return await get_optimization_analytics(
        db,
        user_id=current_user.id,
        days=days,
    )


@router.get("/requests", response_model=RecentRequestsResponse)
async def list_recent_requests(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    days: int = Query(default=30, ge=1, le=90),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> RecentRequestsResponse:
    """Return paginated user-scoped recent request telemetry."""
    return await get_recent_requests(
        db,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        days=days,
    )


@router.get("/quota", response_model=QuotaStatusResponse)
async def get_quota_status(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> QuotaStatusResponse:
    """Return authenticated user's read-only daily/monthly spend quota status."""
    settings: Settings = request.app.state.settings
    return await get_user_quota_status(
        db,
        user_id=current_user.id,
        settings=settings,
    )


@router.get("/alerts", response_model=BudgetAlertsResponse)
async def list_budget_alerts(
    scope: Literal["daily_user", "monthly_user"] | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> BudgetAlertsResponse:
    """Return authenticated user's persisted budget alerts ordered newest first."""
    alerts = await list_user_budget_alerts(
        db,
        user_id=current_user.id,
        scope=scope,
        limit=limit,
    )
    return BudgetAlertsResponse(
        items=[BudgetAlertItem.model_validate(item) for item in alerts]
    )


@router.patch(
    "/alerts/{alert_id}/acknowledge",
    response_model=BudgetAlertItem,
)
async def acknowledge_budget_alert(
    alert_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> BudgetAlertItem:
    """Idempotently acknowledge a budget alert owned by the authenticated user."""
    alert = await acknowledge_user_budget_alert(
        db,
        user_id=current_user.id,
        alert_id=alert_id,
    )
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Budget alert not found",
        )
    return BudgetAlertItem.model_validate(alert)
