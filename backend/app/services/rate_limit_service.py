import ipaddress
import logging
import uuid

from fastapi import HTTPException, Request, status

from app.core.config import Settings
from app.services.redis_service import RedisService

logger = logging.getLogger(__name__)

_RATE_LIMIT_KEY_PREFIX = "lco:rl:v1:"
_MINUTE_WINDOW_SECONDS = 60
_HOUR_WINDOW_SECONDS = 3600


def _is_trusted_proxy(peer_ip: str, trusted_proxies: list[str]) -> bool:
    if not peer_ip or not trusted_proxies:
        return False
    try:
        peer_addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return peer_ip in trusted_proxies

    for entry in trusted_proxies:
        candidate = entry.strip()
        if not candidate:
            continue
        try:
            if "/" in candidate:
                if peer_addr in ipaddress.ip_network(candidate, strict=False):
                    return True
            elif peer_addr == ipaddress.ip_address(candidate):
                return True
        except ValueError:
            if peer_ip == candidate:
                return True
    return False


def _parse_valid_ip(raw: str) -> str | None:
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def extract_client_ip(request: Request, settings: Settings) -> str:
    """Return client IP, trusting forwarded headers only from configured trusted proxies."""
    peer_ip = request.client.host if request.client and request.client.host else "unknown"
    if not _is_trusted_proxy(peer_ip, settings.rate_limit_trusted_proxies):
        return peer_ip

    xff = request.headers.get("x-forwarded-for")
    if xff:
        hops = [part.strip() for part in xff.split(",") if part.strip()]
        for hop in reversed(hops):
            valid = _parse_valid_ip(hop)
            if valid is not None and not _is_trusted_proxy(
                valid, settings.rate_limit_trusted_proxies
            ):
                return valid
        if hops:
            first_valid = _parse_valid_ip(hops[0])
            if first_valid is not None:
                return first_valid

    x_real_ip = request.headers.get("x-real-ip")
    if x_real_ip:
        valid = _parse_valid_ip(x_real_ip)
        if valid is not None:
            return valid

    return peer_ip


async def _enforce_fixed_window(
    redis_service: RedisService | None,
    *,
    settings: Settings,
    key: str,
    limit: int,
    window_seconds: int,
    detail: str,
) -> None:
    """Enforce a Redis fixed-window limit; fail closed on Redis outage."""
    if redis_service is None:
        if settings.app_env.strip().lower() == "production":
            logger.error("Rate limit unavailable in production: redis_service is None")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Rate limiting service temporarily unavailable. Please retry later.",
            )
        return

    outcome = await redis_service.increment_fixed_window(key, window_seconds)
    if outcome is None:
        logger.error("Rate limit unavailable due to Redis failure: key=%s", key)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiting service temporarily unavailable. Please retry later.",
        )

    count, ttl_seconds = outcome
    if count > limit:
        retry_after = max(1, ttl_seconds)
        logger.warning("Rate limit exceeded: key=%s count=%d limit=%d", key, count, limit)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )


async def check_chat_rate_limits(
    redis_service: RedisService | None,
    *,
    api_key_id: uuid.UUID,
    user_id: uuid.UUID,
    settings: Settings,
) -> None:
    """Enforce per-API-key and per-user fixed-window chat rate limits."""
    if not settings.rate_limit_enabled:
        return

    await _enforce_fixed_window(
        redis_service,
        settings=settings,
        key=f"{_RATE_LIMIT_KEY_PREFIX}chat:key:{api_key_id}",
        limit=settings.rate_limit_chat_per_api_key_per_minute,
        window_seconds=_MINUTE_WINDOW_SECONDS,
        detail="API key rate limit exceeded. Please retry later.",
    )
    await _enforce_fixed_window(
        redis_service,
        settings=settings,
        key=f"{_RATE_LIMIT_KEY_PREFIX}chat:user:{user_id}",
        limit=settings.rate_limit_chat_per_user_per_minute,
        window_seconds=_MINUTE_WINDOW_SECONDS,
        detail="User rate limit exceeded. Please retry later.",
    )


async def check_login_rate_limit(
    request: Request,
    redis_service: RedisService | None,
    settings: Settings,
) -> None:
    """Enforce per-client-IP login attempt limit per minute."""
    if not settings.rate_limit_enabled:
        return
    client_ip = extract_client_ip(request, settings)
    await _enforce_fixed_window(
        redis_service,
        settings=settings,
        key=f"{_RATE_LIMIT_KEY_PREFIX}auth:login:ip:{client_ip}",
        limit=settings.rate_limit_login_per_ip_per_minute,
        window_seconds=_MINUTE_WINDOW_SECONDS,
        detail="Too many login attempts. Please retry later.",
    )


async def check_register_rate_limit(
    request: Request,
    redis_service: RedisService | None,
    settings: Settings,
) -> None:
    """Enforce per-client-IP registration limit per hour."""
    if not settings.rate_limit_enabled:
        return
    client_ip = extract_client_ip(request, settings)
    await _enforce_fixed_window(
        redis_service,
        settings=settings,
        key=f"{_RATE_LIMIT_KEY_PREFIX}auth:register:ip:{client_ip}",
        limit=settings.rate_limit_register_per_ip_per_hour,
        window_seconds=_HOUR_WINDOW_SECONDS,
        detail="Too many registration attempts. Please retry later.",
    )
