import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.database.session import get_db_session
from app.models import APIKey, User
from app.providers import (
    BaseProviderAdapter,
    OllamaProviderAdapter,
    OpenAIProviderAdapter,
    ProviderCompletionResponse,
    ProviderConfigError,
    ProviderError,
)
from app.schemas.chat import (
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
)
from app.services.alert_service import evaluate_budget_alerts
from app.services.api_key_service import authenticate_api_key
from app.services.exact_cache_service import (
    build_exact_cache_key,
    get_exact_cached_completion,
    is_exact_cache_eligible,
    is_response_cacheable,
    store_exact_cached_completion,
)
from app.services.provider_health_service import (
    clear_provider_health,
    get_cooldown_seconds_for_error,
    mark_provider_unhealthy,
)
from app.services.quota_service import (
    acquire_quota_reservation,
    release_quota_reservation,
    run_with_quota_lease,
)
from app.services.rate_limit_service import check_chat_rate_limits
from app.services.request_logger import (
    PersistenceError,
    record_cache_hit,
    record_failed_request,
    record_successful_completion,
)
from app.services.routing_service import (
    RoutingDecision,
    RoutingError,
    is_auto_routing_requested,
    select_routing_candidates,
)
from app.services.semantic_cache_service import (
    lookup_semantic_cache,
    store_semantic_cache_entry,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["chat"])


def _extract_bearer_api_key(request: Request) -> str:
    auth_header = request.headers.get("authorization", "")
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
        )
    return parts[1].strip()


async def require_api_key(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> tuple[APIKey, User]:
    """Authenticate client Bearer API key and return (APIKey, User)."""
    raw_key = _extract_bearer_api_key(request)
    auth_result = await authenticate_api_key(db, raw_key)
    if auth_result is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API key",
        )
    return auth_result


def get_openai_adapter(request: Request) -> BaseProviderAdapter:
    """Build an OpenAIProviderAdapter backed by the shared app httpx.AsyncClient."""
    settings: Settings = request.app.state.settings
    return OpenAIProviderAdapter(
        http_client=request.app.state.http_client,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
    )


def _build_adapter_for_provider(
    provider_name: str,
    request: Request,
) -> BaseProviderAdapter:
    """Build the provider adapter for a resolved provider name."""
    settings: Settings = request.app.state.settings
    if provider_name == "ollama":
        return OllamaProviderAdapter(
            http_client=request.app.state.http_client,
            base_url=settings.ollama_base_url,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    return get_openai_adapter(request)


def get_provider_adapter(
    body: ChatCompletionRequest,
    request: Request,
) -> BaseProviderAdapter:
    """Select OllamaProviderAdapter for configured local models, else OpenAIProviderAdapter."""
    settings: Settings = request.app.state.settings
    if is_auto_routing_requested(body.model):
        # Placeholder for FastAPI dependency; actual routing adapter is resolved in the handler.
        if not settings.openai_enabled:
            return _build_adapter_for_provider("ollama", request)
        return get_openai_adapter(request)
    ollama_models = {m.strip() for m in settings.ollama_models if m.strip()}
    if body.model.strip() in ollama_models:
        return _build_adapter_for_provider("ollama", request)
    return get_openai_adapter(request)


def _build_chat_response(result: ProviderCompletionResponse) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=result.model_name,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionChoiceMessage(content=result.content),
                finish_reason=result.finish_reason,
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=result.input_tokens,
            completion_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
        ),
    )


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
)
async def create_chat_completion(
    body: ChatCompletionRequest,
    request: Request,
    auth_ctx: tuple[APIKey, User] = Depends(require_api_key),
    adapter: BaseProviderAdapter = Depends(get_provider_adapter),
) -> ChatCompletionResponse:
    """Non-streaming OpenAI-compatible chat completions endpoint with API key auth."""
    api_key, user = auth_ctx
    start_ns = time.perf_counter_ns()
    request_id = f"req_{uuid.uuid4().hex}"
    session_factory = getattr(request.app.state, "session_factory", None)
    redis_service = getattr(request.app.state, "redis_service", None)
    settings: Settings = request.app.state.settings
    await check_chat_rate_limits(
        redis_service,
        api_key_id=api_key.id,
        user_id=user.id,
        settings=settings,
    )
    bypass_header = request.headers.get("x-cache-bypass")
    is_auto = is_auto_routing_requested(body.model)

    primary_candidate: RoutingDecision | None = None
    fallback_candidate: RoutingDecision | None = None
    if is_auto:
        if session_factory is None:
            raise RoutingError(
                "No eligible configured model is available for this request.",
                status_code=503,
                error_code="routing_unavailable",
            )
        try:
            async with session_factory() as session:
                candidates = await select_routing_candidates(
                    session,
                    body=body,
                    settings=settings,
                    redis_service=redis_service,
                )
        except ProviderError as exc:
            latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
            try:
                await record_failed_request(
                    session_factory,
                    request_id=request_id,
                    api_key_id=api_key.id,
                    model_requested=body.model,
                    status_code=exc.status_code,
                    latency_ms=latency_ms,
                    is_streaming=body.stream,
                )
            except PersistenceError:
                logger.warning(
                    "Unable to persist failed routing record: request_id=%s",
                    request_id,
                )
            raise

        primary_candidate = candidates[0]
        fallback_candidate = next(
            (c for c in candidates[1:] if c.provider_name != primary_candidate.provider_name),
            None,
        )
        effective_body = body.model_copy(update={"model": primary_candidate.model_name})
        active_adapter = _build_adapter_for_provider(primary_candidate.provider_name, request)
    else:
        effective_body = body
        active_adapter = adapter
        if (
            not settings.openai_enabled
            and getattr(active_adapter, "provider_name", "") == "openai"
        ):
            raise ProviderConfigError("OpenAI cloud provider is disabled.")

    # Tier 1: Exact-match Redis cache
    cache_key: str | None = None
    if is_exact_cache_eligible(
        effective_body,
        settings=settings,
        bypass_header=bypass_header,
    ):
        cache_key = build_exact_cache_key(user.id, effective_body)
        cached_result = await get_exact_cached_completion(redis_service, cache_key)
        if cached_result is not None:
            latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
            if session_factory is not None:
                try:
                    await record_cache_hit(
                        session_factory,
                        request_id=request_id,
                        api_key_id=api_key.id,
                        provider_name=cached_result.provider_name,
                        model_requested=body.model,
                        model_used=cached_result.model_name,
                        cached_input_tokens=cached_result.input_tokens,
                        cached_output_tokens=cached_result.output_tokens,
                        latency_ms=latency_ms,
                        baseline_model_name=settings.default_baseline_model,
                        cache_type="exact",
                        is_streaming=body.stream,
                    )
                except PersistenceError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Cache hit succeeded but failed to persist telemetry.",
                    ) from exc

            return _build_chat_response(cached_result)

    # Tier 2: Semantic pgvector cache (only on exact-cache miss)
    semantic_lookup = await lookup_semantic_cache(
        session_factory,
        user_id=user.id,
        body=effective_body,
        adapter=active_adapter,
        settings=settings,
        bypass_header=bypass_header,
    )
    if semantic_lookup.hit is not None:
        semantic_result = semantic_lookup.hit
        latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
        if session_factory is not None:
            try:
                await record_cache_hit(
                    session_factory,
                    request_id=request_id,
                    api_key_id=api_key.id,
                    provider_name=semantic_result.provider_name,
                    model_requested=body.model,
                    model_used=semantic_result.model_name,
                    cached_input_tokens=semantic_result.input_tokens,
                    cached_output_tokens=semantic_result.output_tokens,
                    latency_ms=latency_ms,
                    baseline_model_name=settings.default_baseline_model,
                    cache_type="semantic",
                    is_streaming=body.stream,
                )
            except PersistenceError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Cache hit succeeded but failed to persist telemetry.",
                ) from exc

        return _build_chat_response(semantic_result)

    # Tier 3: Quota reservation + upstream provider call (with bounded fallback)
    quota_candidates: list[tuple[str, str]]
    if primary_candidate is not None:
        quota_candidates = [(primary_candidate.provider_name, primary_candidate.model_name)]
        if fallback_candidate is not None:
            quota_candidates.append(
                (fallback_candidate.provider_name, fallback_candidate.model_name)
            )
    else:
        explicit_provider = getattr(active_adapter, "provider_name", "openai")
        quota_candidates = [(explicit_provider, effective_body.model)]

    reservation = await acquire_quota_reservation(
        session_factory,
        redis_service,
        user_id=user.id,
        api_key_id=api_key.id,
        body=effective_body,
        candidates=quota_candidates,
        settings=settings,
    )

    used_fallback = False
    completed_provider_name = (
        primary_candidate.provider_name
        if primary_candidate is not None
        else getattr(active_adapter, "provider_name", "")
    )

    async def _execute_upstream() -> ProviderCompletionResponse:
        nonlocal used_fallback, completed_provider_name, effective_body
        try:
            return await active_adapter.chat_completion(
                effective_body.model_dump(exclude_none=True)
            )
        except ProviderError as exc:
            cooldown = get_cooldown_seconds_for_error(exc, settings=settings)
            if cooldown is not None and completed_provider_name:
                await mark_provider_unhealthy(redis_service, completed_provider_name, cooldown)

            can_fallback = (
                is_auto
                and exc.retryable
                and fallback_candidate is not None
            )
            if can_fallback and fallback_candidate is not None:
                used_fallback = True
                completed_provider_name = fallback_candidate.provider_name
                effective_body = body.model_copy(update={"model": fallback_candidate.model_name})
                fallback_adapter = _build_adapter_for_provider(
                    fallback_candidate.provider_name, request
                )
                try:
                    return await fallback_adapter.chat_completion(
                        effective_body.model_dump(exclude_none=True)
                    )
                except ProviderError as fallback_exc:
                    fb_cooldown = get_cooldown_seconds_for_error(
                        fallback_exc, settings=settings
                    )
                    if fb_cooldown is not None:
                        await mark_provider_unhealthy(
                            redis_service, fallback_candidate.provider_name, fb_cooldown
                        )
                    latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
                    if session_factory is not None:
                        try:
                            await record_failed_request(
                                session_factory,
                                request_id=request_id,
                                api_key_id=api_key.id,
                                model_requested=body.model,
                                status_code=fallback_exc.status_code,
                                latency_ms=latency_ms,
                                is_streaming=body.stream,
                            )
                        except PersistenceError:
                            logger.warning(
                                "Unable to persist failed request record: request_id=%s",
                                request_id,
                            )
                    raise
            else:
                latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
                if session_factory is not None:
                    try:
                        await record_failed_request(
                            session_factory,
                            request_id=request_id,
                            api_key_id=api_key.id,
                            model_requested=body.model,
                            status_code=exc.status_code,
                            latency_ms=latency_ms,
                            is_streaming=body.stream,
                        )
                    except PersistenceError:
                        logger.warning(
                            "Unable to persist failed request record: request_id=%s",
                            request_id,
                        )
                raise

    try:
        result = await run_with_quota_lease(
            reservation, redis_service, _execute_upstream()
        )

        if completed_provider_name:
            await clear_provider_health(redis_service, completed_provider_name)

        latency_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        if session_factory is not None:
            try:
                await record_successful_completion(
                    session_factory,
                    request_id=request_id,
                    api_key_id=api_key.id,
                    provider_name=result.provider_name,
                    model_requested=body.model,
                    model_used=result.model_name,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=result.total_tokens,
                    latency_ms=latency_ms,
                    baseline_model_name=settings.default_baseline_model,
                    routing_used=is_auto,
                    is_streaming=body.stream,
                )
            except PersistenceError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Completion succeeded but failed to persist usage telemetry.",
                ) from exc
    finally:
        await release_quota_reservation(reservation, redis_service)

    if session_factory is not None:
        await evaluate_budget_alerts(
            session_factory,
            user_id=user.id,
            settings=settings,
        )

    if is_response_cacheable(result):
        if used_fallback:
            if is_exact_cache_eligible(
                effective_body, settings=settings, bypass_header=bypass_header
            ):
                fallback_cache_key = build_exact_cache_key(user.id, effective_body)
                await store_exact_cached_completion(
                    redis_service,
                    fallback_cache_key,
                    result,
                    ttl_seconds=settings.exact_cache_ttl_seconds,
                )
        elif cache_key is not None:
            await store_exact_cached_completion(
                redis_service,
                cache_key,
                result,
                ttl_seconds=settings.exact_cache_ttl_seconds,
            )

    if (
        not used_fallback
        and semantic_lookup.query_embedding is not None
        and is_response_cacheable(result)
    ):
        await store_semantic_cache_entry(
            session_factory,
            user_id=user.id,
            body=effective_body,
            result=result,
            embedding=semantic_lookup.query_embedding,
            settings=settings,
            bypass_header=bypass_header,
        )

    return _build_chat_response(result)
