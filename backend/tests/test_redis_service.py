from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis


async def test_redis_service_set_get_delete() -> None:
    svc = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]
    assert await svc.ping() == (True, "ok")
    assert await svc.set("health:probe", "1", ttl_seconds=30) is True
    assert await svc.get("health:probe") == "1"
    assert await svc.delete("health:probe") is True
    assert await svc.get("health:probe") is None


async def test_redis_service_handles_connection_errors_safely() -> None:
    svc = RedisService.from_client(FakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]
    assert await svc.ping() == (False, "error")
    assert await svc.set("k", "v") is False
    assert await svc.get("k") is None
    assert await svc.delete("k") is False
