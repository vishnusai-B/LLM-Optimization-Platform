import pytest

from app.core.config import Settings
from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUpstreamError,
)
from app.services.provider_health_service import (
    clear_provider_health,
    get_cooldown_seconds_for_error,
    is_provider_healthy,
    mark_provider_unhealthy,
)
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis


class _RecordingFakeAsyncRedis(FakeAsyncRedis):
    """FakeAsyncRedis that also records the TTL passed to set()."""

    def __init__(self, should_fail: bool = False) -> None:
        super().__init__(should_fail=should_fail)
        self.ttls: dict[str, int | None] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        ok = await super().set(key, value, ex=ex)
        if ok:
            self.ttls[key] = ex
        return ok


async def test_no_cooldown_key_means_healthy() -> None:
    svc = RedisService.from_client(_RecordingFakeAsyncRedis())  # type: ignore[arg-type]
    assert await is_provider_healthy(svc, "openai") is True
    assert await is_provider_healthy(svc, "ollama") is True


async def test_mark_unhealthy_stores_versioned_key_with_ttl_and_returns_false() -> None:
    fake = _RecordingFakeAsyncRedis()
    svc = RedisService.from_client(fake)  # type: ignore[arg-type]

    await mark_provider_unhealthy(svc, "OpenAI", 60)

    expected_key = "lco:provider_health:v1:openai"
    assert fake._store.get(expected_key) == "unhealthy"
    assert fake.ttls.get(expected_key) == 60
    assert await is_provider_healthy(svc, "openai") is False
    assert await is_provider_healthy(svc, "ollama") is True


async def test_clear_provider_health_removes_cooldown_key() -> None:
    fake = _RecordingFakeAsyncRedis()
    svc = RedisService.from_client(fake)  # type: ignore[arg-type]

    await mark_provider_unhealthy(svc, "ollama", 45)
    assert await is_provider_healthy(svc, "ollama") is False

    await clear_provider_health(svc, "ollama")
    assert await is_provider_healthy(svc, "ollama") is True
    assert "lco:provider_health:v1:ollama" not in fake._store


async def test_health_service_fails_open_when_redis_is_none_or_errors() -> None:
    # redis_service is None
    assert await is_provider_healthy(None, "openai") is True
    await mark_provider_unhealthy(None, "openai", 60)
    await clear_provider_health(None, "openai")

    # Redis outage
    failing_svc = RedisService.from_client(_RecordingFakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]
    assert await is_provider_healthy(failing_svc, "openai") is True
    await mark_provider_unhealthy(failing_svc, "openai", 60)
    await clear_provider_health(failing_svc, "openai")


async def test_invalid_provider_name_and_ttl_handled_safely() -> None:
    fake = _RecordingFakeAsyncRedis()
    svc = RedisService.from_client(fake)  # type: ignore[arg-type]

    await mark_provider_unhealthy(svc, "openai", 0)
    await mark_provider_unhealthy(svc, "openai", -10)
    await mark_provider_unhealthy(svc, "openai", True)  # type: ignore[arg-type]
    await mark_provider_unhealthy(svc, "bad:key:*", 60)
    await mark_provider_unhealthy(svc, "   ", 60)

    assert fake._store == {}
    assert await is_provider_healthy(svc, "bad:key:*") is True
    await clear_provider_health(svc, "bad:key:*")


def test_cooldown_selection_uses_existing_routing_settings() -> None:
    settings = Settings(
        routing_provider_cooldown_seconds=75,
        routing_auth_cooldown_seconds=420,
    )
    assert get_cooldown_seconds_for_error(ProviderRateLimitError(), settings=settings) == 75
    assert get_cooldown_seconds_for_error(ProviderUpstreamError(), settings=settings) == 75
    assert get_cooldown_seconds_for_error(ProviderTimeoutError(), settings=settings) == 75
    assert get_cooldown_seconds_for_error(ProviderAuthError(), settings=settings) == 420
    assert get_cooldown_seconds_for_error(ProviderBadRequestError(), settings=settings) is None
