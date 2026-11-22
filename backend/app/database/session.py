from collections.abc import AsyncGenerator
import logging

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def create_engine_and_sessionmaker(
    settings: Settings,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create async SQLAlchemy engine with pooling and session factory."""
    engine_kwargs: dict[str, object] = {
        "echo": settings.db_echo,
        "pool_pre_ping": True,
    }
    # SQLite (used in isolated unit tests) does not accept QueuePool args
    if not settings.database_url.startswith("sqlite"):
        engine_kwargs["pool_size"] = settings.db_pool_size
        engine_kwargs["max_overflow"] = settings.db_max_overflow
        engine_kwargs["pool_timeout"] = settings.db_pool_timeout

    engine = create_async_engine(settings.database_url, **engine_kwargs)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, session_factory


async def check_database_health(
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> tuple[bool, str]:
    """Execute a real connectivity check against the database."""
    if session_factory is None:
        return False, "unavailable"
    try:
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))
        return True, "ok"
    except Exception as exc:
        logger.warning("Database health check failed: %s", type(exc).__name__)
        return False, "error"


async def get_db_session(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async database session."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        yield session
