import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import logging
import time as py_time
from typing import Any, TypeVar
import uuid

from fastapi import HTTPException, status
from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.models import APIKey, APIRequest, CostRecord, LLMProvider
from app.schemas.analytics import (
    APIKeyQuotaItem,
    QuotaStatusResponse,
    QuotaWindowStatus,
)
from app.schemas.chat import ChatCompletionRequest
from app.services.cost_service import calculate_token_cost, resolve_model_pricing
from app.services.redis_service import RedisService

logger = logging.getLogger(__name__)

_MICROS_PER_USD = Decimal("100000000")
_COST_QUANT = Decimal("0.00000001")
_ZERO_USD = Decimal("0.00000000")
_MAX_SAFE_LUA_INT = 9_007_199_254_740_991
_QUOTA_PREFIX = "lco:quota:v1:"

T = TypeVar("T")


@dataclass(frozen=True)
class QuotaReservation:
    """Active per-request spend reservation tracked in Redis."""

    reservation_id: str
    scope_keys: list[str]
    est_micros: int
    lease_seconds: int


def usd_to_micros(amount: Decimal) -> int:
    """Convert Decimal USD to exact 10^-8 integer units within Lua safe integer range."""
    if amount < Decimal("0"):
        raise ValueError("USD amount must be non-negative")
    micros = int((amount * _MICROS_PER_USD).to_integral_value())
    if micros > _MAX_SAFE_LUA_INT:
        raise ValueError("USD amount exceeds safe Lua integer range")
    return micros


def has_configured_budgets(settings: Settings) -> bool:
    """Return True only when quota enforcement is enabled and at least one cap is set."""
    if not settings.quota_enabled:
        return False
    return any(
        cap is not None
        for cap in (
            settings.quota_daily_usd_per_user,
            settings.quota_monthly_usd_per_user,
            settings.quota_daily_usd_per_api_key,
        )
    )


def utc_daily_bounds(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Return half-open [start_utc, end_utc_exclusive) for the current UTC day."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start = datetime.combine(current.date(), time.min, tzinfo=timezone.utc)
    return start, start + timedelta(days=1)


def utc_monthly_bounds(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Return half-open [start_utc, end_utc_exclusive) for the current UTC month."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start = datetime(current.year, current.month, 1, tzinfo=timezone.utc)
    if current.month == 12:
        end = datetime(current.year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(current.year, current.month + 1, 1, tzinfo=timezone.utc)
    return start, end


async def _sum_spend_micros(
    session: AsyncSession,
    *,
    start_dt: datetime,
    end_dt: datetime,
    user_id: uuid.UUID | None = None,
    api_key_id: uuid.UUID | None = None,
) -> int:
    stmt = (
        select(func.coalesce(func.sum(CostRecord.actual_cost_usd), Decimal("0")))
        .select_from(CostRecord)
        .join(APIRequest, CostRecord.api_request_id == APIRequest.id)
        .join(APIKey, APIRequest.api_key_id == APIKey.id)
        .where(
            APIRequest.cache_hit.is_(False),
            APIRequest.created_at >= start_dt,
            APIRequest.created_at < end_dt,
        )
    )
    if user_id is not None:
        stmt = stmt.where(APIKey.user_id == user_id)
    if api_key_id is not None:
        stmt = stmt.where(APIRequest.api_key_id == api_key_id)

    total = (await session.execute(stmt)).scalar_one()
    return usd_to_micros(Decimal(str(total or "0")))


async def _estimate_max_cost_micros(
    session: AsyncSession,
    *,
    body: ChatCompletionRequest,
    candidates: list[tuple[str, str]],
    settings: Settings,
) -> int:
    combined_text = "\n".join(msg.content for msg in body.messages if msg.content)
    est_in = max(1, (len(combined_text) + 3) // 4)
    est_out = body.max_tokens or settings.quota_default_estimated_output_tokens

    max_micros = 0
    for provider_name, model_name in candidates:
        provider = (
            await session.execute(
                select(LLMProvider).where(
                    LLMProvider.name == provider_name,
                    LLMProvider.is_active.is_(True),
                )
            )
        ).scalar_one_or_none()
        if provider is None:
            continue
        cfg = await resolve_model_pricing(
            session,
            provider_id=provider.id,
            model_used=model_name,
            model_requested=model_name,
        )
        if cfg is None:
            continue
        _, _, est_cost = calculate_token_cost(cfg, est_in, est_out)
        max_micros = max(max_micros, usd_to_micros(est_cost))
    return max_micros


def _build_scopes(
    *,
    user_id: uuid.UUID,
    api_key_id: uuid.UUID,
    settings: Settings,
    now: datetime,
) -> list[tuple[str, str, int, str]]:
    """Return list of (scope_tag, label, limit_micros, scope_kind) for configured caps."""
    scopes: list[tuple[str, str, int, str]] = []
    day_label = now.strftime("%Y-%m-%d")
    month_label = now.strftime("%Y-%m")

    if settings.quota_daily_usd_per_user is not None:
        scopes.append(
            (
                f"user:{user_id}:daily:{day_label}",
                "Daily user spend quota exceeded.",
                usd_to_micros(settings.quota_daily_usd_per_user),
                "user_daily",
            )
        )
    if settings.quota_monthly_usd_per_user is not None:
        scopes.append(
            (
                f"user:{user_id}:monthly:{month_label}",
                "Monthly user spend quota exceeded.",
                usd_to_micros(settings.quota_monthly_usd_per_user),
                "user_monthly",
            )
        )
    if settings.quota_daily_usd_per_api_key is not None:
        scopes.append(
            (
                f"key:{api_key_id}:daily:{day_label}",
                "Daily API key spend quota exceeded.",
                usd_to_micros(settings.quota_daily_usd_per_api_key),
                "key_daily",
            )
        )
    return scopes


async def acquire_quota_reservation(
    session_factory: async_sessionmaker[AsyncSession] | None,
    redis_service: RedisService | None,
    *,
    user_id: uuid.UUID,
    api_key_id: uuid.UUID,
    body: ChatCompletionRequest,
    candidates: list[tuple[str, str]],
    settings: Settings,
) -> QuotaReservation | None:
    """Acquire an atomic, lease-backed spend reservation; fail closed on DB/Redis outages."""
    if not has_configured_budgets(settings):
        return None

    if session_factory is None or redis_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Spend quota enforcement service is unavailable.",
        )

    lock_key = f"{_QUOTA_PREFIX}lock:user:{user_id}"
    lock_token = uuid.uuid4().hex
    deadline = py_time.monotonic() + 2.0
    acquired: bool | None = False

    while True:
        acquired = await redis_service.acquire_lock(
            lock_key, lock_token, settings.quota_lock_ttl_ms
        )
        if acquired is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Spend quota reservation service is unavailable.",
            )
        if acquired:
            break
        if py_time.monotonic() >= deadline:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Spend quota coordination timed out; please retry.",
            )
        await asyncio.sleep(0.02)

    try:
        now = datetime.now(timezone.utc)
        scopes = _build_scopes(
            user_id=user_id, api_key_id=api_key_id, settings=settings, now=now
        )
        day_start, day_end = utc_daily_bounds(now)
        month_start, month_end = utc_monthly_bounds(now)

        try:
            async with session_factory() as session:
                est_micros = await _estimate_max_request_cost(
                    session, body=body, candidates=candidates, settings=settings
                )
                committed_and_limits: list[int] = []
                for _, _, limit_micros, kind in scopes:
                    if kind == "user_daily":
                        committed = await _sum_spend_micros(
                            session, start_dt=day_start, end_dt=day_end, user_id=user_id
                        )
                    elif kind == "user_monthly":
                        committed = await _sum_spend_micros(
                            session, start_dt=month_start, end_dt=month_end, user_id=user_id
                        )
                    else:
                        committed = await _sum_spend_micros(
                            session,
                            start_dt=day_start,
                            end_dt=day_end,
                            api_key_id=api_key_id,
                        )
                    committed_and_limits.extend((committed, limit_micros))
        except SQLAlchemyError as exc:
            logger.warning("Quota database query failed: err=%s", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Spend quota database check failed.",
            ) from exc

        scope_keys: list[str] = []
        for scope_tag, _, _, _ in scopes:
            scope_keys.append(f"{_QUOTA_PREFIX}amt:{scope_tag}")
            scope_keys.append(f"{_QUOTA_PREFIX}exp:{scope_tag}")

        reservation_id = uuid.uuid4().hex
        now_ms = int(now.timestamp() * 1000)
        expires_at_ms = now_ms + (settings.quota_lease_seconds * 1000)
        key_ttl_seconds = settings.quota_lease_seconds * 4

        reserved = await redis_service.reserve_quota(
            scope_keys=scope_keys,
            reservation_id=reservation_id,
            est_micros=est_micros,
            now_ms=now_ms,
            expires_at_ms=expires_at_ms,
            key_ttl_seconds=key_ttl_seconds,
            committed_and_limits=committed_and_limits,
        )
        if reserved is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Spend quota reservation service is unavailable.",
            )
        if not reserved:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Configured spend quota exceeded.",
                headers={"X-Error-Code": "QUOTA_EXCEEDED"},
            )

        return QuotaReservation(
            reservation_id=reservation_id,
            scope_keys=scope_keys,
            est_micros=est_micros,
            lease_seconds=settings.quota_lease_seconds,
        )
    finally:
        await redis_service.release_lock(lock_key, lock_token)


async def _estimate_max_request_cost(
    session: AsyncSession,
    *,
    body: ChatCompletionRequest,
    candidates: list[tuple[str, str]],
    settings: Settings,
) -> int:
    return await _estimate_max_cost_micros(
        session, body=body, candidates=candidates, settings=settings
    )


async def release_quota_reservation(
    reservation: QuotaReservation | None,
    redis_service: RedisService | None,
) -> None:
    """Idempotently release an active quota reservation by unique reservation ID."""
    if reservation is None or redis_service is None:
        return
    await redis_service.release_quota(
        scope_keys=reservation.scope_keys,
        reservation_id=reservation.reservation_id,
    )


async def run_with_quota_lease(
    reservation: QuotaReservation | None,
    redis_service: RedisService | None,
    coro: Coroutine[Any, Any, T],
) -> T:
    """Execute upstream coroutine while renewing the quota lease; abort if lease is lost."""
    if reservation is None or redis_service is None:
        return await coro

    upstream_task: asyncio.Task[T] = asyncio.create_task(coro)
    renew_interval = max(0.05, reservation.lease_seconds / 2.0)
    lease_lost = False

    async def _heartbeat() -> None:
        nonlocal lease_lost
        while not upstream_task.done():
            await asyncio.sleep(renew_interval)
            if upstream_task.done():
                break
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            new_exp_ms = int(now_ms + (reservation.lease_seconds * 1000))
            ok = await redis_service.renew_quota_lease(
                scope_keys=reservation.scope_keys,
                reservation_id=reservation.reservation_id,
                new_expires_at_ms=new_exp_ms,
                key_ttl_seconds=max(1, int(reservation.lease_seconds * 4)),
            )
            if ok is not True:
                lease_lost = True
                upstream_task.cancel()
                break

    heartbeat_task = asyncio.create_task(_heartbeat())
    try:
        return await upstream_task
    except asyncio.CancelledError:
        if lease_lost:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Spend quota lease lost; request aborted.",
            ) from None
        raise
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass


def _micros_to_usd(micros: int) -> Decimal:
    return (Decimal(micros) / _MICROS_PER_USD).quantize(
        _COST_QUANT, rounding=ROUND_HALF_UP
    )


def _compute_window_status(
    *,
    limit: Decimal | None,
    spent: Decimal,
    resets_at: datetime,
    quota_enabled: bool,
) -> QuotaWindowStatus:
    if not quota_enabled or limit is None:
        return QuotaWindowStatus(
            limit_usd=None,
            spent_usd=spent,
            remaining_usd=None,
            resets_at=resets_at,
        )
    quantized_limit = limit.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
    remaining = max(_ZERO_USD, (quantized_limit - spent).quantize(_COST_QUANT, rounding=ROUND_HALF_UP))
    return QuotaWindowStatus(
        limit_usd=quantized_limit,
        spent_usd=spent,
        remaining_usd=remaining,
        resets_at=resets_at,
    )


async def get_user_quota_status(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    settings: Settings,
    now: datetime | None = None,
) -> QuotaStatusResponse:
    """Return read-only daily/monthly spend quota status for the authenticated user."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    day_start, day_end = utc_daily_bounds(current)
    month_start, month_end = utc_monthly_bounds(current)

    daily_spent = _micros_to_usd(
        await _sum_spend_micros(
            session, start_dt=day_start, end_dt=day_end, user_id=user_id
        )
    )
    monthly_spent = _micros_to_usd(
        await _sum_spend_micros(
            session, start_dt=month_start, end_dt=month_end, user_id=user_id
        )
    )

    active_keys = list(
        (
            await session.execute(
                select(APIKey)
                .where(
                    APIKey.user_id == user_id,
                    APIKey.is_active.is_(True),
                    APIKey.revoked_at.is_(None),
                    or_(APIKey.expires_at.is_(None), APIKey.expires_at > current),
                )
                .order_by(APIKey.created_at.desc())
            )
        )
        .scalars()
        .all()
    )

    key_spend_map: dict[uuid.UUID, Decimal] = {}
    if active_keys:
        key_ids = [k.id for k in active_keys]
        rows = (
            await session.execute(
                select(
                    APIRequest.api_key_id,
                    func.coalesce(func.sum(CostRecord.actual_cost_usd), Decimal("0")),
                )
                .select_from(CostRecord)
                .join(APIRequest, CostRecord.api_request_id == APIRequest.id)
                .where(
                    APIRequest.api_key_id.in_(key_ids),
                    APIRequest.cache_hit.is_(False),
                    APIRequest.created_at >= day_start,
                    APIRequest.created_at < day_end,
                )
                .group_by(APIRequest.api_key_id)
            )
        ).all()
        for key_id_val, total_val in rows:
            if key_id_val is not None:
                key_spend_map[key_id_val] = Decimal(str(total_val or "0")).quantize(
                    _COST_QUANT, rounding=ROUND_HALF_UP
                )

    key_limit: Decimal | None = (
        settings.quota_daily_usd_per_api_key.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
        if settings.quota_enabled and settings.quota_daily_usd_per_api_key is not None
        else None
    )

    api_key_items: list[APIKeyQuotaItem] = []
    for key in active_keys:
        k_spent = key_spend_map.get(key.id, _ZERO_USD)
        k_remaining = (
            max(_ZERO_USD, (key_limit - k_spent).quantize(_COST_QUANT, rounding=ROUND_HALF_UP))
            if key_limit is not None
            else None
        )
        api_key_items.append(
            APIKeyQuotaItem(
                id=key.id,
                name=key.name,
                key_prefix=key.key_prefix,
                daily_spent_usd=k_spent,
                daily_remaining_usd=k_remaining,
            )
        )

    return QuotaStatusResponse(
        quota_enabled=settings.quota_enabled,
        currency="USD",
        daily_user=_compute_window_status(
            limit=settings.quota_daily_usd_per_user,
            spent=daily_spent,
            resets_at=day_end,
            quota_enabled=settings.quota_enabled,
        ),
        monthly_user=_compute_window_status(
            limit=settings.quota_monthly_usd_per_user,
            spent=monthly_spent,
            resets_at=month_end,
            quota_enabled=settings.quota_enabled,
        ),
        daily_api_key_limit_usd=key_limit,
        api_keys=api_key_items,
    )
