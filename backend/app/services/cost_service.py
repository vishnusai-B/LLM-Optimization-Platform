from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import re
import uuid

from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import LLMProvider, ModelConfig

_ONE_MILLION = Decimal("1000000")
_COST_QUANT = Decimal("0.00000001")
_PCT_QUANT = Decimal("0.01")
_ZERO_COST = Decimal("0.00000000")
_ZERO_PCT = Decimal("0.00")
_SNAPSHOT_DATE_RE = re.compile(r"^(.+)-\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class CostCalculation:
    """Exact Decimal monetary breakdown for a single completion."""

    input_cost_usd: Decimal
    output_cost_usd: Decimal
    actual_cost_usd: Decimal
    baseline_cost_usd: Decimal | None
    savings_usd: Decimal | None
    savings_pct: Decimal | None
    avoided_cost_usd: Decimal | None = None
    savings_source: str | None = None


def _validate_tokens(input_tokens: int, output_tokens: int) -> None:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")


def calculate_token_cost(
    model_cfg: ModelConfig,
    input_tokens: int,
    output_tokens: int,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (input_cost_usd, output_cost_usd, total_cost_usd) as quantized Decimals."""
    _validate_tokens(input_tokens, output_tokens)

    in_rate = Decimal(str(model_cfg.input_cost_per_1m))
    out_rate = Decimal(str(model_cfg.output_cost_per_1m))

    raw_in = (Decimal(input_tokens) * in_rate) / _ONE_MILLION
    raw_out = (Decimal(output_tokens) * out_rate) / _ONE_MILLION

    input_cost = raw_in.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
    output_cost = raw_out.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
    total_cost = (raw_in + raw_out).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
    return input_cost, output_cost, total_cost


def compute_cost_breakdown(
    *,
    actual_model: ModelConfig,
    baseline_model: ModelConfig | None,
    input_tokens: int,
    output_tokens: int,
) -> CostCalculation:
    """Compute actual cost, baseline cost, savings, and savings percentage."""
    input_cost, output_cost, actual_cost = calculate_token_cost(
        actual_model, input_tokens, output_tokens
    )

    if baseline_model is None:
        return CostCalculation(
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            actual_cost_usd=actual_cost,
            baseline_cost_usd=None,
            savings_usd=None,
            savings_pct=None,
        )

    _, _, baseline_cost = calculate_token_cost(
        baseline_model, input_tokens, output_tokens
    )
    savings = (baseline_cost - actual_cost).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
    if baseline_cost > Decimal("0"):
        savings_pct = ((savings / baseline_cost) * Decimal("100")).quantize(
            _PCT_QUANT, rounding=ROUND_HALF_UP
        )
    else:
        savings_pct = _ZERO_PCT

    return CostCalculation(
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        actual_cost_usd=actual_cost,
        baseline_cost_usd=baseline_cost,
        savings_usd=savings,
        savings_pct=savings_pct,
    )


async def _find_active_model(
    session: AsyncSession, provider_id: uuid.UUID, model_name: str
) -> ModelConfig | None:
    stmt = select(ModelConfig).where(
        ModelConfig.provider_id == provider_id,
        ModelConfig.model_name == model_name,
        ModelConfig.is_active.is_(True),
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def resolve_model_pricing(
    session: AsyncSession,
    *,
    provider_id: uuid.UUID,
    model_used: str,
    model_requested: str,
) -> ModelConfig | None:
    """Deterministically resolve active ModelConfig for a provider.

    1. Exact match on model_used.
    2. Exact match on model_requested (if different).
    3. Strip strict -YYYY-MM-DD snapshot suffix from model_used and exact match.
    """
    cfg = await _find_active_model(session, provider_id, model_used)
    if cfg is not None:
        return cfg

    if model_requested and model_requested != model_used:
        cfg = await _find_active_model(session, provider_id, model_requested)
        if cfg is not None:
            return cfg

    match = _SNAPSHOT_DATE_RE.match(model_used)
    if match:
        return await _find_active_model(session, provider_id, match.group(1))

    return None


async def _find_active_baseline_across_providers(
    session: AsyncSession, model_name: str
) -> ModelConfig | None:
    stmt = (
        select(ModelConfig)
        .join(LLMProvider, ModelConfig.provider_id == LLMProvider.id)
        .where(
            ModelConfig.model_name == model_name,
            ModelConfig.is_active.is_(True),
            LLMProvider.is_active.is_(True),
        )
        .order_by(
            case((LLMProvider.name == "openai", 0), else_=1),
            LLMProvider.name.asc(),
        )
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def resolve_baseline_pricing(
    session: AsyncSession,
    *,
    baseline_model_name: str,
    preferred_provider_id: uuid.UUID | None = None,
) -> ModelConfig | None:
    """Resolve active baseline ModelConfig, preferring the request provider then OpenAI."""
    if not baseline_model_name or not baseline_model_name.strip():
        return None

    if preferred_provider_id is not None:
        preferred = await resolve_model_pricing(
            session,
            provider_id=preferred_provider_id,
            model_used=baseline_model_name,
            model_requested=baseline_model_name,
        )
        if preferred is not None:
            return preferred

    cfg = await _find_active_baseline_across_providers(session, baseline_model_name)
    if cfg is not None:
        return cfg

    match = _SNAPSHOT_DATE_RE.match(baseline_model_name)
    if match:
        return await _find_active_baseline_across_providers(session, match.group(1))

    return None
