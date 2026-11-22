from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import logging
from typing import Literal
import uuid

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.models import BudgetAlert
from app.services.quota_service import (
    _micros_to_usd,
    _sum_spend_micros,
    utc_daily_bounds,
    utc_monthly_bounds,
)

logger = logging.getLogger(__name__)

_ALERT_THRESHOLDS: tuple[tuple[int, str], ...] = (
    (50, "info"),
    (80, "warning"),
    (100, "critical"),
)
_COST_QUANT = Decimal("0.00000001")
_ZERO_USD = Decimal("0.00000000")


def _dialect_insert(session: AsyncSession, model: type):
    dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
    if dialect == "sqlite":
        return sqlite_insert(model)
    return pg_insert(model)


def _crossed_thresholds(
    spent_usd: Decimal, limit_usd: Decimal
) -> list[tuple[int, str]]:
    """Return all (threshold_pct, severity) pairs crossed using exact Decimal math.

    Policy for a zero budget limit (`limit_usd == 0`):
    - Zero spend (`spent_usd == 0`) produces no alerts.
    - Positive spend (`spent_usd > 0`) treats the budget as 100% exhausted and
      triggers only the 100% `critical` alert without dividing by zero.
    """
    if spent_usd <= _ZERO_USD:
        return []
    if limit_usd <= _ZERO_USD:
        return [(100, "critical")]

    spent_pct_basis = spent_usd * Decimal("100")
    return [
        (pct, severity)
        for pct, severity in _ALERT_THRESHOLDS
        if spent_pct_basis >= (limit_usd * Decimal(pct))
    ]


async def evaluate_budget_alerts(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    user_id: uuid.UUID,
    settings: Settings,
    now: datetime | None = None,
) -> int:
    """Evaluate user daily/monthly spend thresholds and atomically persist new alerts.

    Uses PostgreSQL/SQLite `ON CONFLICT DO NOTHING` against `uq_budget_alert_once`
    so concurrent requests never create duplicate alerts. Never raises to callers.
    """
    if session_factory is None or not settings.quota_enabled:
        return 0

    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    scopes: list[tuple[str, datetime, datetime, str, Decimal]] = []

    if settings.quota_daily_usd_per_user is not None:
        day_start, day_end = utc_daily_bounds(current)
        scopes.append(
            (
                "daily_user",
                day_start,
                day_end,
                current.strftime("%Y-%m-%d"),
                settings.quota_daily_usd_per_user,
            )
        )

    if settings.quota_monthly_usd_per_user is not None:
        month_start, month_end = utc_monthly_bounds(current)
        scopes.append(
            (
                "monthly_user",
                month_start,
                month_end,
                current.strftime("%Y-%m"),
                settings.quota_monthly_usd_per_user,
            )
        )

    if not scopes:
        return 0

    inserted_count = 0
    try:
        async with session_factory() as session:
            for scope, start_dt, end_dt, period_key, raw_limit in scopes:
                spent_micros = await _sum_spend_micros(
                    session,
                    start_dt=start_dt,
                    end_dt=end_dt,
                    user_id=user_id,
                )
                spent_usd = _micros_to_usd(spent_micros)
                limit_usd = raw_limit.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)

                crossed = _crossed_thresholds(spent_usd, limit_usd)
                for pct, severity in crossed:
                    stmt = (
                        _dialect_insert(session, BudgetAlert)
                        .values(
                            user_id=user_id,
                            scope=scope,
                            period_key=period_key,
                            threshold_pct=pct,
                            severity=severity,
                            spent_usd=spent_usd,
                            limit_usd=limit_usd,
                            created_at=current,
                        )
                        .on_conflict_do_nothing(
                            index_elements=[
                                "user_id",
                                "scope",
                                "period_key",
                                "threshold_pct",
                            ]
                        )
                    )
                    res = await session.execute(stmt)
                    if res.rowcount and res.rowcount > 0:
                        inserted_count += int(res.rowcount)
                        logger.info(
                            "Budget alert recorded: user_id=%s scope=%s period=%s threshold=%d",
                            user_id,
                            scope,
                            period_key,
                            pct,
                        )

            await session.commit()
    except Exception as exc:
        logger.warning(
            "Budget alert evaluation failed: user_id=%s err=%s",
            user_id,
            type(exc).__name__,
        )
        return 0

    return inserted_count


async def list_user_budget_alerts(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    scope: Literal["daily_user", "monthly_user"] | None = None,
    limit: int = 20,
) -> list[BudgetAlert]:
    """Return user-scoped budget alerts ordered newest first."""
    bounded_limit = max(1, min(limit, 100))
    stmt = select(BudgetAlert).where(BudgetAlert.user_id == user_id)
    if scope is not None:
        stmt = stmt.where(BudgetAlert.scope == scope)
    stmt = stmt.order_by(
        BudgetAlert.created_at.desc(),
        BudgetAlert.threshold_pct.desc(),
    ).limit(bounded_limit)
    return list((await session.execute(stmt)).scalars().all())


async def acknowledge_user_budget_alert(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    alert_id: uuid.UUID,
) -> BudgetAlert | None:
    """Idempotently acknowledge a budget alert owned by user_id."""
    stmt = select(BudgetAlert).where(
        BudgetAlert.id == alert_id,
        BudgetAlert.user_id == user_id,
    )
    alert = (await session.execute(stmt)).scalar_one_or_none()
    if alert is None:
        return None

    if alert.acknowledged_at is None:
        alert.acknowledged_at = datetime.now(timezone.utc)
        await session.commit()
        await session.refresh(alert)

    return alert
