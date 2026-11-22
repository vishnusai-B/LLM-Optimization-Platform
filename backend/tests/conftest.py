from collections.abc import AsyncIterator
import time

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.main import create_app
from app.models import APIKey, Base, User
from app.services.api_key_service import create_user_api_key
from app.services.auth_service import hash_password
from app.services.redis_service import RedisService


class FakeAsyncRedis:
    """In-memory async Redis stub for isolated unit tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self._store: dict[str, str] = {}
        self._counters: dict[str, tuple[int, float]] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self._zsets: dict[str, dict[str, float]] = {}
        self._now = time.monotonic

    async def eval(
        self, script: str, numkeys: int, *keys_and_args: str
    ) -> object:
        if self.should_fail:
            raise RedisConnectionError("Simulated Redis outage")
        keys = list(keys_and_args[:numkeys])
        args = list(keys_and_args[numkeys:])

        if "INCR" in script and "EXPIRE" in script:
            key = keys[0]
            ttl_s = int(args[0])
            now = self._now()
            entry = self._counters.get(key)
            if entry is None or now >= entry[1]:
                expires_at = now + ttl_s
                self._counters[key] = (1, expires_at)
                return [1, ttl_s]
            count = entry[0] + 1
            self._counters[key] = (count, entry[1])
            remaining = max(1, int(entry[1] - now + 0.999))
            return [count, remaining]

        if "'PEXPIRE'" in script:
            key = keys[0]
            token, _ttl_ms = args[0], int(args[1])
            return 1 if self._store.get(key) == token else 0

        if "'DEL'" in script:
            key = keys[0]
            token = args[0]
            if self._store.get(key) == token:
                del self._store[key]
                return 1
            return 0

        if "ZRANGEBYSCORE" in script:
            rid = args[0]
            est = int(args[1])
            now_ms = int(args[2])
            exp_ms = int(args[3])
            n = numkeys // 2
            for i in range(n):
                amt_k = keys[2 * i]
                exp_k = keys[2 * i + 1]
                committed = int(args[5 + 2 * i])
                limit = int(args[5 + 2 * i + 1])
                zset = self._zsets.setdefault(exp_k, {})
                hmap = self._hashes.setdefault(amt_k, {})
                expired_ids = [m for m, score in zset.items() if score <= now_ms]
                for old_id in expired_ids:
                    zset.pop(old_id, None)
                    hmap.pop(old_id, None)
                inflight = sum(int(v) for v in hmap.values())
                if committed + inflight + est > limit:
                    return 0
            for i in range(n):
                amt_k = keys[2 * i]
                exp_k = keys[2 * i + 1]
                self._hashes.setdefault(amt_k, {})[rid] = str(est)
                self._zsets.setdefault(exp_k, {})[rid] = float(exp_ms)
            return 1

        if "HEXISTS" in script:
            rid = args[0]
            new_exp_ms = int(args[1])
            n = numkeys // 2
            for i in range(n):
                if rid not in self._hashes.get(keys[2 * i], {}):
                    return 0
            for i in range(n):
                self._zsets.setdefault(keys[2 * i + 1], {})[rid] = float(new_exp_ms)
            return 1

        if "HDEL" in script:
            rid = args[0]
            n = numkeys // 2
            for i in range(n):
                self._hashes.get(keys[2 * i], {}).pop(rid, None)
                self._zsets.get(keys[2 * i + 1], {}).pop(rid, None)
            return 1

        raise NotImplementedError("Unsupported Lua script in FakeAsyncRedis")

    async def ping(self) -> bool:
        if self.should_fail:
            raise RedisConnectionError("Simulated Redis outage")
        return True

    async def get(self, key: str) -> str | None:
        if self.should_fail:
            raise RedisConnectionError("Simulated Redis outage")
        return self._store.get(key)

    async def set(
        self,
        key: str,
        value: str,
        ex: int | None = None,
        nx: bool = False,
        px: int | None = None,
    ) -> bool:
        if self.should_fail:
            raise RedisConnectionError("Simulated Redis outage")
        if nx and key in self._store:
            return False
        self._store[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        if self.should_fail:
            raise RedisConnectionError("Simulated Redis outage")
        removed = 0
        for key in keys:
            if key in self._store:
                del self._store[key]
                removed += 1
        return removed

    async def aclose(self) -> None:
        return None


@pytest_asyncio.fixture
async def sqlite_session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest.fixture
def build_unit_app(sqlite_session_factory: async_sessionmaker[AsyncSession]):
    def _builder(*, redis_fail: bool = False, db_fail: bool = False) -> FastAPI:
        settings = Settings(
            database_url="sqlite+aiosqlite:///:memory:",
            redis_url="redis://localhost:6379/0",
        )
        app = create_app(settings)
        app.state.session_factory = None if db_fail else sqlite_session_factory
        app.state.redis_service = RedisService.from_client(
            FakeAsyncRedis(should_fail=redis_fail)  # type: ignore[arg-type]
        )
        return app

    return _builder


async def create_test_client(app: FastAPI) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")


async def seed_test_api_key(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    email: str = "proxy-test@example.com",
    name: str = "test-proxy-key",
) -> tuple[User, APIKey, str]:
    async with session_factory() as session:
        user = User(email=email, password_hash=hash_password("TestPassword123!"))
        session.add(user)
        await session.commit()
        await session.refresh(user)
        api_key, raw_key = await create_user_api_key(
            session, user_id=user.id, name=name
        )
        return user, api_key, raw_key
