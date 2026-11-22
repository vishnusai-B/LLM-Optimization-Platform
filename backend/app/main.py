from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import httpx

from app.api.analytics import router as analytics_router
from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.keys import router as keys_router
from app.api.system import router as system_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import MaxBodySizeMiddleware, SecurityHeadersMiddleware
from app.database.session import create_engine_and_sessionmaker
from app.services.auth_service import ensure_jwt_configured
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.redis_service import RedisService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage database pool and Redis client startup/shutdown lifecycle."""
    settings: Settings = app.state.settings
    engine, session_factory = create_engine_and_sessionmaker(settings)
    redis_service = RedisService(
        settings.redis_url,
        socket_timeout=settings.redis_socket_timeout,
    )
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout=settings.openai_timeout_seconds, connect=10.0)
    )

    app.state.started_at = time.monotonic()
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.redis_service = redis_service
    app.state.http_client = http_client

    try:
        await seed_default_pricing(
            session_factory,
            openai_base_url=settings.openai_base_url,
        )
        await seed_ollama_pricing(
            session_factory,
            ollama_base_url=settings.ollama_base_url,
        )
    except Exception as exc:
        logger.warning(
            "Default pricing seed skipped at startup: %s", type(exc).__name__
        )

    logger.info("Backend resources initialized (env=%s)", settings.app_env)

    try:
        yield
    finally:
        await http_client.aclose()
        await redis_service.close()
        await engine.dispose()
        logger.info("Backend resources closed cleanly")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    is_production = cfg.app_env.strip().lower() == "production"
    if is_production:
        ensure_jwt_configured(cfg)
    configure_logging(cfg.log_level)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        lifespan=lifespan,
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
    )
    app.state.settings = cfg
    app.state.started_at = time.monotonic()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=cfg.max_request_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    register_exception_handlers(app)
    app.include_router(health_router)
    if not is_production:
        app.include_router(system_router)
    app.include_router(auth_router)
    app.include_router(keys_router)
    app.include_router(analytics_router)
    app.include_router(chat_router)
    return app


app = create_app()
