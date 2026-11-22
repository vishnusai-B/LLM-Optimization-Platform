from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import re
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import SEMANTIC_CACHE_EMBEDDING_DIM, Settings
from app.models.semantic_cache import SemanticCacheEntry
from app.providers.base import BaseProviderAdapter, ProviderCompletionResponse, ProviderError
from app.schemas.chat import ChatCompletionRequest

logger = logging.getLogger(__name__)


class _SemanticCachedPayload(BaseModel):
    provider_name: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    content: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    finish_reason: Literal["stop"] = "stop"


@dataclass(frozen=True)
class SemanticCacheLookupResult:
    """Outcome of a semantic cache lookup, preserving reusable request metadata."""

    hit: ProviderCompletionResponse | None = None
    query_embedding: list[float] | None = None
    parameter_hash: str | None = None
    normalized_fingerprint: str | None = None


def normalize_prompt_text(text: str) -> str:
    """Trim and collapse whitespace while preserving case and punctuation."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        raise ValueError("Prompt text must not be blank")
    return normalized


def extract_final_user_prompt(body: ChatCompletionRequest) -> str | None:
    """Extract and normalize the final user message, or return None if invalid."""
    if not body.messages:
        return None
    last_message = body.messages[-1]
    if last_message.role != "user":
        return None
    try:
        return normalize_prompt_text(last_message.content)
    except ValueError:
        return None


def build_semantic_parameter_hash(body: ChatCompletionRequest) -> str:
    """Hash all response-affecting context except the final user message."""
    payload = body.model_dump(mode="json", exclude_none=True)
    non_message_params = {k: v for k, v in payload.items() if k != "messages"}
    prefix_messages = [
        msg.model_dump(mode="json", exclude_none=True) for msg in body.messages[:-1]
    ]
    canonical = json.dumps(
        {
            "params": non_message_params,
            "prefix_messages": prefix_messages,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_normalized_fingerprint(normalized_prompt: str, parameter_hash: str) -> str:
    """Build a deterministic SHA-256 fingerprint from normalized prompt and parameter hash."""
    canonical = json.dumps(
        {
            "normalized_prompt": normalized_prompt,
            "parameter_hash": parameter_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_semantic_cache_eligible(
    body: ChatCompletionRequest,
    *,
    settings: Settings,
    bypass_header: str | None = None,
) -> bool:
    """Return True only when semantic caching is enabled and safe for the request."""
    if not settings.cache_enabled or not settings.semantic_cache_enabled:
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
    if extract_final_user_prompt(body) is None:
        return False
    return True


def _validate_embedding_vector(
    vector: list[float],
    *,
    expected_dim: int = SEMANTIC_CACHE_EMBEDDING_DIM,
) -> list[float]:
    if not isinstance(vector, list) or len(vector) != expected_dim:
        raise ValueError("Embedding vector has invalid dimensions")
    validated: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Embedding vector contains non-numeric values")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Embedding vector contains non-finite values")
        validated.append(fval)
    return validated


async def generate_prompt_embedding(
    normalized_prompt: str,
    *,
    adapter: BaseProviderAdapter,
    settings: Settings,
) -> list[float] | None:
    """Generate a validated schema-dimension embedding; treat provider errors as a miss."""
    embedding_model = (
        settings.ollama_embedding_model
        if getattr(adapter, "provider_name", "") == "ollama"
        else settings.embedding_model
    )
    try:
        raw_vector = await adapter.create_embedding(
            text=normalized_prompt,
            model=embedding_model,
            dimensions=settings.embedding_dimensions,
        )
        return _validate_embedding_vector(
            raw_vector,
            expected_dim=SEMANTIC_CACHE_EMBEDDING_DIM,
        )
    except (ProviderError, ValueError, TypeError) as exc:
        logger.warning(
            "Semantic embedding generation skipped: err=%s",
            type(exc).__name__,
        )
        return None


def _build_similarity_statement(
    *,
    user_id: uuid.UUID,
    model: str,
    parameter_hash: str,
    query_embedding: list[float],
    similarity_threshold: float,
    now: datetime,
) -> Any:
    max_distance = 1.0 - similarity_threshold
    distance_expr = SemanticCacheEntry.embedding.cosine_distance(query_embedding)
    return (
        select(SemanticCacheEntry)
        .where(
            SemanticCacheEntry.user_id == user_id,
            SemanticCacheEntry.model == model,
            SemanticCacheEntry.parameter_hash == parameter_hash,
            SemanticCacheEntry.expires_at > now,
            distance_expr <= max_distance,
        )
        .order_by(distance_expr.asc())
        .limit(1)
    )


async def lookup_semantic_cache(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    user_id: uuid.UUID,
    body: ChatCompletionRequest,
    adapter: BaseProviderAdapter,
    settings: Settings,
    bypass_header: str | None = None,
) -> SemanticCacheLookupResult:
    """Look up a tenant-scoped, non-expired semantic cache match via pgvector."""
    if not is_semantic_cache_eligible(body, settings=settings, bypass_header=bypass_header):
        return SemanticCacheLookupResult()

    normalized_prompt = extract_final_user_prompt(body)
    if normalized_prompt is None:
        return SemanticCacheLookupResult()

    parameter_hash = build_semantic_parameter_hash(body)
    normalized_fingerprint = build_normalized_fingerprint(normalized_prompt, parameter_hash)

    query_embedding = await generate_prompt_embedding(
        normalized_prompt,
        adapter=adapter,
        settings=settings,
    )
    if query_embedding is None or session_factory is None:
        return SemanticCacheLookupResult(
            query_embedding=query_embedding,
            parameter_hash=parameter_hash,
            normalized_fingerprint=normalized_fingerprint,
        )

    stmt = _build_similarity_statement(
        user_id=user_id,
        model=body.model,
        parameter_hash=parameter_hash,
        query_embedding=query_embedding,
        similarity_threshold=settings.semantic_cache_similarity_threshold,
        now=datetime.now(timezone.utc),
    )

    try:
        async with session_factory() as session:
            candidate = (await session.execute(stmt)).scalar_one_or_none()
    except SQLAlchemyError as exc:
        logger.warning(
            "Semantic cache lookup failed: err=%s",
            type(exc).__name__,
        )
        return SemanticCacheLookupResult(
            query_embedding=query_embedding,
            parameter_hash=parameter_hash,
            normalized_fingerprint=normalized_fingerprint,
        )

    if candidate is None:
        return SemanticCacheLookupResult(
            query_embedding=query_embedding,
            parameter_hash=parameter_hash,
            normalized_fingerprint=normalized_fingerprint,
        )

    try:
        parsed = _SemanticCachedPayload.model_validate(candidate.response_json)
    except (ValidationError, ValueError, TypeError):
        return SemanticCacheLookupResult(
            query_embedding=query_embedding,
            parameter_hash=parameter_hash,
            normalized_fingerprint=normalized_fingerprint,
        )

    return SemanticCacheLookupResult(
        hit=ProviderCompletionResponse(
            provider_name=parsed.provider_name,
            model_name=parsed.model_name,
            content=parsed.content,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            total_tokens=parsed.total_tokens,
            finish_reason=parsed.finish_reason,
        ),
        query_embedding=query_embedding,
        parameter_hash=parameter_hash,
        normalized_fingerprint=normalized_fingerprint,
    )


async def store_semantic_cache_entry(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    user_id: uuid.UUID,
    body: ChatCompletionRequest,
    result: ProviderCompletionResponse,
    embedding: list[float],
    settings: Settings,
    bypass_header: str | None = None,
) -> bool:
    """Persist a complete stop response and validated embedding; fail open on DB errors."""
    if session_factory is None:
        return False
    if not is_semantic_cache_eligible(body, settings=settings, bypass_header=bypass_header):
        return False
    if result.finish_reason != "stop":
        return False

    normalized_prompt = extract_final_user_prompt(body)
    if normalized_prompt is None:
        return False

    try:
        validated_embedding = _validate_embedding_vector(
            embedding,
            expected_dim=SEMANTIC_CACHE_EMBEDDING_DIM,
        )
        validated_payload = _SemanticCachedPayload(
            provider_name=result.provider_name,
            model_name=result.model_name,
            content=result.content,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
            finish_reason="stop",
        )
    except (ValidationError, ValueError, TypeError):
        return False

    parameter_hash = build_semantic_parameter_hash(body)
    normalized_fingerprint = build_normalized_fingerprint(normalized_prompt, parameter_hash)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=settings.semantic_cache_ttl_seconds)

    entry = SemanticCacheEntry(
        user_id=user_id,
        model=body.model,
        parameter_hash=parameter_hash,
        normalized_fingerprint=normalized_fingerprint,
        embedding=validated_embedding,
        response_json=validated_payload.model_dump(mode="json"),
        created_at=now,
        expires_at=expires_at,
    )

    try:
        async with session_factory() as session:
            session.add(entry)
            await session.commit()
        return True
    except SQLAlchemyError as exc:
        logger.warning(
            "Semantic cache store failed: err=%s",
            type(exc).__name__,
        )
        return False
