import time

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.database.session import check_database_health
from app.schemas.health import HealthResponse, LivenessResponse, ReadinessResponse
from app.services.redis_service import RedisService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Basic application health endpoint."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/health/live", response_model=LivenessResponse)
async def liveness_check(request: Request) -> LivenessResponse:
    """Check whether the FastAPI process is alive."""
    settings = get_settings()
    started_at = getattr(request.app.state, "started_at", time.monotonic())
    uptime = max(0.0, round(time.monotonic() - started_at, 3))
    return LivenessResponse(
        status="alive",
        service=settings.app_name,
        uptime_seconds=uptime,
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def readiness_check(request: Request) -> JSONResponse:
    """Verify real PostgreSQL and Redis connectivity."""
    session_factory = getattr(request.app.state, "session_factory", None)
    redis_service: RedisService | None = getattr(request.app.state, "redis_service", None)

    db_ok, db_status = await check_database_health(session_factory)
    if redis_service is None:
        redis_ok, redis_status = False, "unavailable"
    else:
        redis_ok, redis_status = await redis_service.ping()

    overall_ok = db_ok and redis_ok
    payload = ReadinessResponse(
        status="ready" if overall_ok else "not_ready",
        postgres=db_status,
        redis=redis_status,
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK if overall_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
