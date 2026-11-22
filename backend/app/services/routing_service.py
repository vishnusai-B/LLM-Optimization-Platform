from dataclasses import dataclass
import re
from typing import Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models import LLMProvider, ModelConfig
from app.providers.base import ProviderError
from app.schemas.chat import ChatCompletionRequest
from app.services.provider_health_service import is_provider_healthy
from app.services.redis_service import RedisService

ComplexityLevel = Literal["simple", "medium", "complex"]

_AUTO_MODEL_ALIASES = frozenset({"auto"})
_COMPLEX_CUES_RE = re.compile(
    r"(```|\b(architect|architecture|refactor|algorithm|theorem|proof|security\s+audit|migration)\b)",
    re.IGNORECASE,
)


class RoutingError(ProviderError):
    """Sanitized error raised when automatic model routing cannot select a model."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        error_code: str = "routing_unavailable",
    ) -> None:
        super().__init__(message, status_code=status_code, error_code=error_code)


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic model selection result for an automatic routing request."""

    provider_name: str
    model_name: str
    tier: str
    complexity: ComplexityLevel
    estimated_tokens: int
    reason: str


def is_auto_routing_requested(model: str) -> bool:
    """Return True only when the caller requested automatic model routing."""
    return model.strip().lower() in _AUTO_MODEL_ALIASES


def estimate_request_complexity(
    body: ChatCompletionRequest,
    *,
    settings: Settings,
) -> tuple[ComplexityLevel, int]:
    """Deterministically estimate complexity and approximate token count."""
    combined_text = "\n".join(msg.content for msg in body.messages if msg.content)
    total_chars = len(combined_text)
    max_output_tokens = body.max_tokens or 0
    estimated_tokens = max(1, (total_chars + 3) // 4) + max_output_tokens
    turn_count = len(body.messages)
    has_complex_cues = bool(_COMPLEX_CUES_RE.search(combined_text))

    if (
        total_chars > settings.routing_medium_max_chars
        or estimated_tokens > 4096
        or turn_count >= 12
        or (has_complex_cues and total_chars > settings.routing_local_max_chars)
    ):
        return "complex", estimated_tokens

    if (
        total_chars > settings.routing_local_max_chars
        or turn_count >= 6
        or has_complex_cues
    ):
        return "medium", estimated_tokens

    return "simple", estimated_tokens


def _is_candidate_usable(
    model_cfg: ModelConfig,
    provider: LLMProvider,
    *,
    settings: Settings,
    estimated_tokens: int,
) -> bool:
    if not model_cfg.is_active or not provider.is_active:
        return False
    if model_cfg.max_context_tokens < estimated_tokens:
        return False

    if provider.provider_type == "openai_compatible" or provider.name == "openai":
        if not settings.openai_enabled:
            return False
        has_key = (
            settings.openai_api_key is not None
            and bool(settings.openai_api_key.get_secret_value().strip())
        )
        return has_key and bool(settings.openai_base_url.strip())

    if provider.provider_type == "ollama" or provider.name == "ollama":
        if not settings.ollama_base_url.strip():
            return False
        configured_models = {m.strip() for m in settings.ollama_models if m.strip()}
        return model_cfg.model_name.strip() in configured_models

    return False


def _tier_priority(
    complexity: ComplexityLevel,
    *,
    prefer_local: bool,
) -> tuple[str, ...]:
    if complexity == "simple":
        return ("local", "cheap", "strong") if prefer_local else ("cheap", "local", "strong")
    if complexity == "medium":
        return ("cheap", "local", "strong")
    return ("strong", "cheap", "local")


def _is_local_or_free(model_cfg: ModelConfig, provider: LLMProvider) -> bool:
    return (
        model_cfg.tier == "local"
        or provider.provider_type == "ollama"
        or provider.name == "ollama"
        or (model_cfg.input_cost_per_1m == 0 and model_cfg.output_cost_per_1m == 0)
    )


def _to_decision(
    model_cfg: ModelConfig,
    provider: LLMProvider,
    *,
    complexity: ComplexityLevel,
    estimated_tokens: int,
    reason: str,
) -> RoutingDecision:
    return RoutingDecision(
        provider_name=provider.name,
        model_name=model_cfg.model_name,
        tier=model_cfg.tier,
        complexity=complexity,
        estimated_tokens=estimated_tokens,
        reason=reason,
    )


async def select_routing_candidates(
    session: AsyncSession,
    *,
    body: ChatCompletionRequest,
    settings: Settings,
    redis_service: RedisService | None = None,
) -> list[RoutingDecision]:
    """Return ordered, active, context-eligible, and healthy routing candidates."""
    if not settings.routing_enabled:
        raise RoutingError(
            "Automatic model routing is disabled.",
            status_code=400,
            error_code="routing_disabled",
        )

    complexity, estimated_tokens = estimate_request_complexity(body, settings=settings)

    stmt = (
        select(ModelConfig, LLMProvider)
        .join(LLMProvider, ModelConfig.provider_id == LLMProvider.id)
        .where(ModelConfig.is_active.is_(True), LLMProvider.is_active.is_(True))
    )
    rows = (await session.execute(stmt)).all()

    usable: list[tuple[ModelConfig, LLMProvider]] = [
        (model_cfg, provider)
        for model_cfg, provider in rows
        if _is_candidate_usable(
            model_cfg,
            provider,
            settings=settings,
            estimated_tokens=estimated_tokens,
        )
    ]

    if not usable:
        raise RoutingError(
            "No eligible configured model is available for this request.",
            status_code=503,
            error_code="routing_unavailable",
        )

    provider_health: dict[str, bool] = {}
    for _, provider in usable:
        if provider.name not in provider_health:
            provider_health[provider.name] = await is_provider_healthy(
                redis_service, provider.name
            )

    healthy_usable = [
        (model_cfg, provider)
        for model_cfg, provider in usable
        if provider_health[provider.name]
    ]

    # If local inference was preferred for a simple request and a local provider exists
    # but is currently unhealthy, do not silently escalate to paid cloud unless permitted.
    local_unhealthy = any(
        _is_local_or_free(model_cfg, provider) and not provider_health[provider.name]
        for model_cfg, provider in usable
    )
    if (
        complexity == "simple"
        and settings.routing_prefer_local
        and local_unhealthy
        and not settings.routing_allow_cloud_fallback
    ):
        healthy_usable = [
            (model_cfg, provider)
            for model_cfg, provider in healthy_usable
            if _is_local_or_free(model_cfg, provider)
        ]

    if not healthy_usable:
        raise RoutingError(
            "No eligible configured model is available for this request.",
            status_code=503,
            error_code="routing_unavailable",
        )

    tier_order = _tier_priority(complexity, prefer_local=settings.routing_prefer_local)
    ordered: list[tuple[ModelConfig, LLMProvider, str]] = []
    seen_ids: set[object] = set()

    for target_tier in tier_order:
        tier_matches = [
            (model_cfg, provider)
            for model_cfg, provider in healthy_usable
            if model_cfg.tier == target_tier
        ]
        tier_matches.sort(
            key=lambda pair: (
                pair[0].input_cost_per_1m + pair[0].output_cost_per_1m,
                pair[0].model_name,
            )
        )
        for model_cfg, provider in tier_matches:
            ordered.append((model_cfg, provider, f"{complexity}_tier_{model_cfg.tier}"))
            seen_ids.add(model_cfg.id)

    remaining = [
        (model_cfg, provider)
        for model_cfg, provider in healthy_usable
        if model_cfg.id not in seen_ids
    ]
    remaining.sort(
        key=lambda pair: (
            pair[0].input_cost_per_1m + pair[0].output_cost_per_1m,
            pair[0].model_name,
        )
    )
    for model_cfg, provider in remaining:
        ordered.append((model_cfg, provider, f"{complexity}_fallback_{model_cfg.tier}"))

    # Never fall back from a selected local/free primary model to a paid cloud model
    # unless routing_allow_cloud_fallback is explicitly enabled.
    primary_model, primary_provider, _ = ordered[0]
    if _is_local_or_free(primary_model, primary_provider) and not settings.routing_allow_cloud_fallback:
        ordered = [
            item
            for item in ordered
            if _is_local_or_free(item[0], item[1])
        ]

    return [
        _to_decision(
            model_cfg,
            provider,
            complexity=complexity,
            estimated_tokens=estimated_tokens,
            reason=reason,
        )
        for model_cfg, provider, reason in ordered
    ]


async def select_routed_model(
    session: AsyncSession,
    *,
    body: ChatCompletionRequest,
    settings: Settings,
    redis_service: RedisService | None = None,
) -> RoutingDecision:
    """Select an active, configured, healthy model matching request complexity and context limits."""
    candidates = await select_routing_candidates(
        session,
        body=body,
        settings=settings,
        redis_service=redis_service,
    )
    return candidates[0]
