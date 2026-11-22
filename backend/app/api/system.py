from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.system import SystemInfoResponse

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/info", response_model=SystemInfoResponse)
async def get_system_info() -> SystemInfoResponse:
    """Return safe application and infrastructure metadata without exposing secrets."""
    settings = get_settings()
    return SystemInfoResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        log_level=settings.log_level,
        database_target=settings.safe_database_target(),
        redis_target=settings.safe_redis_target(),
        cors_origins=settings.cors_origins,
    )
