from decimal import Decimal
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import APIRequest, CostRecord, LLMProvider, UsageRecord
from app.services.cost_service import (
    CostCalculation,
    calculate_token_cost,
    compute_cost_breakdown,
    resolve_baseline_pricing,
    resolve_model_pricing,
)

logger = logging.getLogger(__name__)


class PersistenceError(Exception):
    """Sanitized error raised when database telemetry persistence fails."""


async def record_successful_completion(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    request_id: str,
    api_key_id: uuid.UUID | None = None,
    provider_name: str,
    model_requested: str,
    model_used: str,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    latency_ms: int,
    baseline_model_name: str,
    routing_used: bool = False,
    is_streaming: bool = False,
) -> CostCalculation | None:
    """Atomically persist APIRequest, UsageRecord, and CostRecord (when pricing exists).

    Never stores prompts, completions, or raw API keys.
    Raises PersistenceError after automatic rollback if DB persistence fails.
    """
    try:
        async with session_factory() as session:
            provider = (
                await session.execute(
                    select(LLMProvider).where(
                        LLMProvider.name == provider_name,
                        LLMProvider.is_active.is_(True),
                    )
                )
            ).scalar_one_or_none()

            actual_cfg = None
            if provider is not None:
                actual_cfg = await resolve_model_pricing(
                    session,
                    provider_id=provider.id,
                    model_used=model_used,
                    model_requested=model_requested,
                )
            baseline_cfg = await resolve_baseline_pricing(
                session,
                baseline_model_name=baseline_model_name,
                preferred_provider_id=provider.id if provider is not None else None,
            )

            api_request = APIRequest(
                request_id=request_id,
                api_key_id=api_key_id,
                client_key_hash=None,
                model_requested=model_requested,
                model_used=model_used,
                provider_name=provider_name.strip() or None,
                routing_used=routing_used,
                status_code=200,
                latency_ms=max(0, latency_ms),
                is_streaming=is_streaming,
            )
            session.add(api_request)
            await session.flush()

            usage_record = UsageRecord(
                api_request_id=api_request.id,
                provider_id=provider.id if provider is not None else None,
                model_config_id=actual_cfg.id if actual_cfg is not None else None,
                input_tokens=max(0, input_tokens),
                output_tokens=max(0, output_tokens),
                total_tokens=max(0, total_tokens),
            )
            session.add(usage_record)

            cost_calc: CostCalculation | None = None
            if actual_cfg is not None:
                raw_calc = compute_cost_breakdown(
                    actual_model=actual_cfg,
                    baseline_model=baseline_cfg,
                    input_tokens=max(0, input_tokens),
                    output_tokens=max(0, output_tokens),
                )
                if routing_used:
                    savings_source = "routing"
                    if raw_calc.savings_usd is not None:
                        avoided_cost_usd = (
                            raw_calc.savings_usd
                            if raw_calc.savings_usd >= Decimal("0")
                            else Decimal("0.00000000")
                        )
                    else:
                        avoided_cost_usd = None
                else:
                    savings_source = "none"
                    avoided_cost_usd = None

                cost_calc = CostCalculation(
                    input_cost_usd=raw_calc.input_cost_usd,
                    output_cost_usd=raw_calc.output_cost_usd,
                    actual_cost_usd=raw_calc.actual_cost_usd,
                    baseline_cost_usd=raw_calc.baseline_cost_usd,
                    savings_usd=raw_calc.savings_usd,
                    savings_pct=raw_calc.savings_pct,
                    avoided_cost_usd=avoided_cost_usd,
                    savings_source=savings_source,
                )
                cost_record = CostRecord(
                    api_request_id=api_request.id,
                    actual_cost_usd=cost_calc.actual_cost_usd,
                    baseline_cost_usd=cost_calc.baseline_cost_usd,
                    savings_usd=cost_calc.savings_usd,
                    avoided_cost_usd=avoided_cost_usd,
                    savings_source=savings_source,
                    currency="USD",
                )
                session.add(cost_record)

            await session.commit()
            return cost_calc
    except Exception as exc:
        logger.error(
            "Failed to persist completion telemetry: request_id=%s err=%s",
            request_id,
            type(exc).__name__,
        )
        raise PersistenceError("Failed to persist request telemetry.") from exc


async def record_failed_request(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    request_id: str,
    api_key_id: uuid.UUID | None = None,
    model_requested: str,
    status_code: int,
    latency_ms: int,
    is_streaming: bool = False,
) -> None:
    """Persist only an APIRequest row for failed upstream calls (no usage or cost)."""
    try:
        async with session_factory() as session:
            api_request = APIRequest(
                request_id=request_id,
                api_key_id=api_key_id,
                client_key_hash=None,
                model_requested=model_requested,
                model_used=None,
                status_code=status_code,
                latency_ms=max(0, latency_ms),
                is_streaming=is_streaming,
            )
            session.add(api_request)
            await session.commit()
    except Exception as exc:
        logger.error(
            "Failed to persist failed request record: request_id=%s err=%s",
            request_id,
            type(exc).__name__,
        )
        raise PersistenceError("Failed to persist failed request telemetry.") from exc


async def record_cache_hit(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    request_id: str,
    api_key_id: uuid.UUID | None = None,
    provider_name: str,
    model_requested: str,
    model_used: str,
    cached_input_tokens: int,
    cached_output_tokens: int,
    latency_ms: int,
    baseline_model_name: str,
    cache_type: str = "exact",
    is_streaming: bool = False,
) -> CostCalculation:
    """Persist cache-hit telemetry with zero upstream tokens/cost and full baseline savings."""
    zero_cost = Decimal("0.00000000")
    try:
        async with session_factory() as session:
            provider = (
                await session.execute(
                    select(LLMProvider).where(
                        LLMProvider.name == provider_name,
                        LLMProvider.is_active.is_(True),
                    )
                )
            ).scalar_one_or_none()

            avoided_cfg = None
            if provider is not None:
                avoided_cfg = await resolve_model_pricing(
                    session,
                    provider_id=provider.id,
                    model_used=model_used,
                    model_requested=model_requested,
                )

            baseline_cfg = await resolve_baseline_pricing(
                session,
                baseline_model_name=baseline_model_name,
                preferred_provider_id=provider.id if provider is not None else None,
            )

            api_request = APIRequest(
                request_id=request_id,
                api_key_id=api_key_id,
                client_key_hash=None,
                model_requested=model_requested,
                model_used=model_used,
                provider_name=provider_name.strip() or None,
                routing_used=False,
                status_code=200,
                latency_ms=max(0, latency_ms),
                is_streaming=is_streaming,
                cache_hit=True,
                cache_type=cache_type,
            )
            session.add(api_request)
            await session.flush()

            usage_record = UsageRecord(
                api_request_id=api_request.id,
                provider_id=None,
                model_config_id=None,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )
            session.add(usage_record)

            avoided_cost_usd: Decimal | None = None
            savings_source: str | None = None
            if avoided_cfg is not None:
                _, _, avoided_cost_usd = calculate_token_cost(
                    avoided_cfg,
                    max(0, cached_input_tokens),
                    max(0, cached_output_tokens),
                )
                if cache_type == "exact":
                    savings_source = "exact_cache"
                elif cache_type == "semantic":
                    savings_source = "semantic_cache"

            baseline_cost: Decimal | None = None
            savings: Decimal | None = None
            savings_pct: Decimal | None = None
            if baseline_cfg is not None:
                _, _, baseline_cost = calculate_token_cost(
                    baseline_cfg,
                    max(0, cached_input_tokens),
                    max(0, cached_output_tokens),
                )
                savings = baseline_cost
                savings_pct = Decimal("100.00") if baseline_cost > Decimal("0") else Decimal("0.00")

            cost_record = CostRecord(
                api_request_id=api_request.id,
                actual_cost_usd=zero_cost,
                baseline_cost_usd=baseline_cost,
                savings_usd=savings,
                avoided_cost_usd=avoided_cost_usd,
                savings_source=savings_source,
                currency="USD",
            )
            session.add(cost_record)

            await session.commit()
            return CostCalculation(
                input_cost_usd=zero_cost,
                output_cost_usd=zero_cost,
                actual_cost_usd=zero_cost,
                baseline_cost_usd=baseline_cost,
                savings_usd=savings,
                savings_pct=savings_pct,
                avoided_cost_usd=avoided_cost_usd,
                savings_source=savings_source,
            )
    except Exception as exc:
        logger.error(
            "Failed to persist cache-hit telemetry: request_id=%s err=%s",
            request_id,
            type(exc).__name__,
        )
        raise PersistenceError("Failed to persist cache-hit telemetry.") from exc
