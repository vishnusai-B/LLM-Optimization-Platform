import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_FIXED_WINDOW_LUA = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
    return {count, tonumber(ARGV[1])}
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
    ttl = tonumber(ARGV[1])
end
return {count, ttl}
"""

_LOCK_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

_LOCK_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

_QUOTA_RESERVE_LUA = """
local rid = ARGV[1]
local est = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local exp_ms = tonumber(ARGV[4])
local key_ttl = tonumber(ARGV[5])
local n = #KEYS / 2

for i = 1, n do
    local amt_k = KEYS[2 * i - 1]
    local exp_k = KEYS[2 * i]
    local committed = tonumber(ARGV[5 + 2 * i - 1])
    local limit = tonumber(ARGV[5 + 2 * i])

    local expired = redis.call('ZRANGEBYSCORE', exp_k, '-inf', now_ms)
    for _, old_id in ipairs(expired) do
        redis.call('HDEL', amt_k, old_id)
        redis.call('ZREM', exp_k, old_id)
    end

    local inflight = 0
    for _, v in ipairs(redis.call('HVALS', amt_k)) do
        inflight = inflight + tonumber(v)
    end

    if committed + inflight + est > limit then
        return 0
    end
end

for i = 1, n do
    local amt_k = KEYS[2 * i - 1]
    local exp_k = KEYS[2 * i]
    redis.call('HSET', amt_k, rid, tostring(est))
    redis.call('ZADD', exp_k, exp_ms, rid)
    redis.call('EXPIRE', amt_k, key_ttl)
    redis.call('EXPIRE', exp_k, key_ttl)
end
return 1
"""

_QUOTA_RENEW_LUA = """
local rid = ARGV[1]
local new_exp_ms = tonumber(ARGV[2])
local key_ttl = tonumber(ARGV[3])
local n = #KEYS / 2

for i = 1, n do
    local amt_k = KEYS[2 * i - 1]
    if redis.call('HEXISTS', amt_k, rid) == 0 then
        return 0
    end
end

for i = 1, n do
    local amt_k = KEYS[2 * i - 1]
    local exp_k = KEYS[2 * i]
    redis.call('ZADD', exp_k, new_exp_ms, rid)
    redis.call('EXPIRE', amt_k, key_ttl)
    redis.call('EXPIRE', exp_k, key_ttl)
end
return 1
"""

_QUOTA_RELEASE_LUA = """
local rid = ARGV[1]
local n = #KEYS / 2
for i = 1, n do
    redis.call('HDEL', KEYS[2 * i - 1], rid)
    redis.call('ZREM', KEYS[2 * i], rid)
end
return 1
"""


class RedisService:
    """Async Redis client wrapper with safe error handling and lifecycle control."""

    def __init__(self, redis_url: str, socket_timeout: float = 5.0) -> None:
        self._client: Redis = Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_timeout,
        )

    @classmethod
    def from_client(cls, client: Redis) -> "RedisService":
        instance = cls.__new__(cls)
        instance._client = client
        return instance

    async def ping(self) -> tuple[bool, str]:
        """Verify real Redis connectivity."""
        try:
            ok = await self._client.ping()
            return (True, "ok") if ok else (False, "error")
        except (RedisError, OSError) as exc:
            logger.warning("Redis ping failed: %s", type(exc).__name__)
            return False, "error"

    async def get(self, key: str) -> str | None:
        try:
            return await self._client.get(key)
        except (RedisError, OSError) as exc:
            logger.warning("Redis GET failed for key '%s': %s", key, type(exc).__name__)
            return None

    async def set(self, key: str, value: str, ttl_seconds: int | None = None) -> bool:
        try:
            result = await self._client.set(key, value, ex=ttl_seconds)
            return bool(result)
        except (RedisError, OSError) as exc:
            logger.warning("Redis SET failed for key '%s': %s", key, type(exc).__name__)
            return False

    async def delete(self, key: str) -> bool:
        try:
            deleted = await self._client.delete(key)
            return deleted > 0
        except (RedisError, OSError) as exc:
            logger.warning("Redis DELETE failed for key '%s': %s", key, type(exc).__name__)
            return False

    async def increment_fixed_window(
        self, key: str, window_seconds: int
    ) -> tuple[int, int] | None:
        """Atomically increment a fixed-window counter and return (count, ttl_seconds)."""
        try:
            result = await self._client.eval(_FIXED_WINDOW_LUA, 1, key, str(window_seconds))
            if not isinstance(result, (list, tuple)) or len(result) != 2:
                return None
            return int(result[0]), max(1, int(result[1]))
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Redis rate-limit increment failed for key '%s': %s",
                key,
                type(exc).__name__,
            )
            return None

    async def acquire_lock(self, key: str, token: str, ttl_ms: int) -> bool | None:
        """Acquire a short-lived lock; returns True/False, or None on Redis error."""
        try:
            ok = await self._client.set(key, token, nx=True, px=ttl_ms)
            return bool(ok)
        except (RedisError, OSError) as exc:
            logger.warning("Redis lock acquire failed for '%s': %s", key, type(exc).__name__)
            return None

    async def renew_lock(self, key: str, token: str, ttl_ms: int) -> bool | None:
        """Renew lock TTL only if token matches; returns True/False, or None on error."""
        try:
            res = await self._client.eval(_LOCK_RENEW_LUA, 1, key, token, str(ttl_ms))
            return int(res) == 1
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning("Redis lock renew failed for '%s': %s", key, type(exc).__name__)
            return None

    async def release_lock(self, key: str, token: str) -> bool:
        """Release lock only if token matches; never raises."""
        try:
            res = await self._client.eval(_LOCK_RELEASE_LUA, 1, key, token)
            return int(res) == 1
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning("Redis lock release failed for '%s': %s", key, type(exc).__name__)
            return False

    async def reserve_quota(
        self,
        *,
        scope_keys: list[str],
        reservation_id: str,
        est_micros: int,
        now_ms: int,
        expires_at_ms: int,
        key_ttl_seconds: int,
        committed_and_limits: list[int],
    ) -> bool | None:
        """Atomically prune expired leases, verify budgets, and reserve; None on Redis error."""
        try:
            args = [
                reservation_id,
                str(est_micros),
                str(now_ms),
                str(expires_at_ms),
                str(key_ttl_seconds),
                *(str(v) for v in committed_and_limits),
            ]
            res = await self._client.eval(_QUOTA_RESERVE_LUA, len(scope_keys), *scope_keys, *args)
            return int(res) == 1
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning("Redis quota reserve failed: %s", type(exc).__name__)
            return None

    async def renew_quota_lease(
        self,
        *,
        scope_keys: list[str],
        reservation_id: str,
        new_expires_at_ms: int,
        key_ttl_seconds: int,
    ) -> bool | None:
        """Extend lease for an active reservation; False if lost, None on Redis error."""
        try:
            res = await self._client.eval(
                _QUOTA_RENEW_LUA,
                len(scope_keys),
                *scope_keys,
                reservation_id,
                str(new_expires_at_ms),
                str(key_ttl_seconds),
            )
            return int(res) == 1
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning("Redis quota lease renew failed: %s", type(exc).__name__)
            return None

    async def release_quota(
        self,
        *,
        scope_keys: list[str],
        reservation_id: str,
    ) -> bool:
        """Idempotently release a reservation by ID; never raises."""
        try:
            await self._client.eval(
                _QUOTA_RELEASE_LUA,
                len(scope_keys),
                *scope_keys,
                reservation_id,
            )
            return True
        except (RedisError, OSError, ValueError, TypeError) as exc:
            logger.warning("Redis quota release failed: %s", type(exc).__name__)
            return False

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except (RedisError, OSError) as exc:
            logger.warning("Redis close warning: %s", type(exc).__name__)
