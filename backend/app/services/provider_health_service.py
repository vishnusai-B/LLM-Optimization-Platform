import logging
import re

from app.core.config import Settings
from app.providers.base import ProviderAuthError, ProviderError
from app.services.redis_service import RedisService

logger = logging.getLogger(__name__)

_HEALTH_KEY_PREFIX = "lco:provider_health:v1:"
_PROVIDER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _build_health_key(provider_name: str) -> str | None:
    if not isinstance(provider_name, str):
        return None
    normalized = provider_name.strip().lower()
    if not _PROVIDER_NAME_RE.match(normalized):
        return None
    return f"{_HEALTH_KEY_PREFIX}{normalized}"


def get_cooldown_seconds_for_error(
    exc: ProviderError,
    *,
    settings: Settings,
) -> int | None:
    """Return the configured cooldown TTL for health-affecting errors, or None."""
    if not exc.affects_health:
        return None
    if isinstance(exc, ProviderAuthError):
        return settings.routing_auth_cooldown_seconds
    return settings.routing_provider_cooldown_seconds


async def is_provider_healthy(
    redis_service: RedisService | None,
    provider_name: str,
) -> bool:
    """Return False only when an active cooldown key exists; fail open on Redis errors."""
    if redis_service is None:
        return True

    key = _build_health_key(provider_name)
    if key is None:
        logger.warning("Invalid provider name for health check; failing open.")
        return True

    try:
        value = await redis_service.get(key)
    except Exception as exc:
        logger.warning(
            "Provider health check failed open: provider=%s err=%s",
            provider_name.strip().lower(),
            type(exc).__name__,
        )
        return True

    return value is None


async def mark_provider_unhealthy(
    redis_service: RedisService | None,
    provider_name: str,
    ttl_seconds: int,
) -> None:
    """Record a temporary provider cooldown key in Redis; never raise on failure."""
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
        logger.warning("Ignoring invalid provider cooldown TTL: ttl=%r", ttl_seconds)
        return

    key = _build_health_key(provider_name)
    if key is None:
        logger.warning("Ignoring invalid provider name when marking unhealthy.")
        return

    if redis_service is None:
        logger.warning(
            "Redis unavailable; skipping unhealthy mark for provider=%s",
            provider_name.strip().lower(),
        )
        return

    try:
        stored = await redis_service.set(key, "unhealthy", ttl_seconds=ttl_seconds)
        if not stored:
            logger.warning(
                "Failed to store provider health cooldown: provider=%s",
                provider_name.strip().lower(),
            )
    except Exception as exc:
        logger.warning(
            "Error storing provider health cooldown: provider=%s err=%s",
            provider_name.strip().lower(),
            type(exc).__name__,
        )


async def clear_provider_health(
    redis_service: RedisService | None,
    provider_name: str,
) -> None:
    """Clear a provider cooldown key after recovery; fail open if Redis is unavailable."""
    if redis_service is None:
        return

    key = _build_health_key(provider_name)
    if key is None:
        logger.warning("Ignoring invalid provider name when clearing health.")
        return

    try:
        await redis_service.delete(key)
    except Exception as exc:
        logger.warning(
            "Error clearing provider health cooldown: provider=%s err=%s",
            provider_name.strip().lower(),
            type(exc).__name__,
        )
