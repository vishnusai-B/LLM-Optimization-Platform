import hashlib
import json
from typing import Literal
import uuid

from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings
from app.providers.base import ProviderCompletionResponse
from app.schemas.chat import ChatCompletionRequest
from app.services.redis_service import RedisService

_CACHE_KEY_PREFIX = "lco:exact:v1:"


class _CachedCompletionPayload(BaseModel):
    provider_name: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    content: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    finish_reason: Literal["stop"] = "stop"


def build_exact_cache_key(user_id: uuid.UUID, body: ChatCompletionRequest) -> str:
    """Build a deterministic, tenant-scoped SHA-256 Redis key without raw prompts."""
    canonical = json.dumps(
        {
            "user_id": str(user_id),
            "payload": body.model_dump(mode="json", exclude_none=True),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{_CACHE_KEY_PREFIX}{digest}"


def is_exact_cache_eligible(
    body: ChatCompletionRequest,
    *,
    settings: Settings,
    bypass_header: str | None = None,
) -> bool:
    """Return True only when exact-match caching is safe and explicitly allowed."""
    if not settings.cache_enabled:
        return False
    if bypass_header is not None and bypass_header.strip().lower() == "true":
        return False
    if body.stream is True:
        return False
    if body.temperature is None or body.temperature != 0.0:
        return False
    if getattr(body, "model_extra", None):
        return False
    if getattr(body, "tools", None) is not None or getattr(body, "response_format", None) is not None:
        return False
    return True


def is_response_cacheable(result: ProviderCompletionResponse) -> bool:
    """Cache only complete, successful responses."""
    return result.finish_reason == "stop"


async def get_exact_cached_completion(
    redis_service: RedisService | None,
    key: str,
) -> ProviderCompletionResponse | None:
    """Fetch and validate a cached completion; treat any error or invalid payload as a miss."""
    if redis_service is None:
        return None

    raw = await redis_service.get(key)
    if not raw:
        return None

    try:
        parsed = _CachedCompletionPayload.model_validate_json(raw)
    except (ValidationError, ValueError, TypeError):
        return None

    return ProviderCompletionResponse(
        provider_name=parsed.provider_name,
        model_name=parsed.model_name,
        content=parsed.content,
        input_tokens=parsed.input_tokens,
        output_tokens=parsed.output_tokens,
        total_tokens=parsed.total_tokens,
        finish_reason=parsed.finish_reason,
    )


async def store_exact_cached_completion(
    redis_service: RedisService | None,
    key: str,
    result: ProviderCompletionResponse,
    *,
    ttl_seconds: int,
) -> bool:
    """Serialize and store a complete response in Redis; never raise on failure."""
    if redis_service is None or not is_response_cacheable(result):
        return False

    try:
        payload = _CachedCompletionPayload(
            provider_name=result.provider_name,
            model_name=result.model_name,
            content=result.content,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
            finish_reason="stop",
        )
        serialized = payload.model_dump_json()
    except (ValidationError, ValueError, TypeError):
        return False

    return await redis_service.set(key, serialized, ttl_seconds=ttl_seconds)
