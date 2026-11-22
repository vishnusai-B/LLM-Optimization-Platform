from fastapi import HTTPException
from pydantic import SecretStr, ValidationError
import pytest

from app.core.config import Settings
from app.main import create_app
from tests.conftest import create_test_client


def test_settings_validation_rejects_invalid_log_level() -> None:
    with pytest.raises(ValidationError):
        Settings(log_level="VERBOSE")


def test_settings_validation_rejects_empty_urls() -> None:
    with pytest.raises(ValidationError):
        Settings(database_url="   ")
    with pytest.raises(ValidationError):
        Settings(redis_url="")


def test_safe_target_masks_credentials() -> None:
    settings = Settings(
        database_url="postgresql+asyncpg://admin:super_secret_pw@db.internal:5432/prod_db",
        redis_url="redis://:redis_secret@redis.internal:6379/1",
    )
    assert "super_secret_pw" not in settings.safe_database_target()
    assert settings.safe_database_target() == "db.internal:5432/prod_db"
    assert "redis_secret" not in settings.safe_redis_target()
    assert settings.safe_redis_target() == "redis.internal:6379/1"


async def test_system_info_endpoint_hides_secrets(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        resp = await client.get("/api/v1/system/info")

    assert resp.status_code == 200
    body = resp.json()
    assert body["app_name"] == "LLM Cost Optimizer"
    assert "optimizer_secret" not in str(body)


async def test_unknown_route_returns_consistent_error_shape(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        resp = await client.get("/api/v1/does-not-exist")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error"]["code"] == 404
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


def _valid_prod_kwargs() -> dict[str, object]:
    return {
        "app_env": "production",
        "database_url": "postgresql+asyncpg://prod_user:strong_unique_pw_99@db.internal:5432/llm_optimizer",
        "jwt_secret_key": SecretStr("a" * 32),
        "cors_origins": ["https://app.example.com"],
        "db_echo": False,
    }


def test_production_rejects_missing_and_short_jwt_secret() -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["jwt_secret_key"] = None
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(**kwargs)

    kwargs["jwt_secret_key"] = SecretStr("too-short-secret")
    with pytest.raises(ValidationError, match="32 characters") as exc_info:
        Settings(**kwargs)
    assert "too-short-secret" not in str(exc_info.value)

    # Also verify startup guard via create_app if Settings validation were bypassed
    unvalidated = Settings.model_construct(**{** _valid_prod_kwargs(), "jwt_secret_key": None})
    with pytest.raises(HTTPException) as startup_exc:
        create_app(unvalidated)
    assert startup_exc.value.status_code == 503


def test_production_rejects_insecure_db_default_and_db_echo() -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["database_url"] = (
        "postgresql+asyncpg://optimizer:optimizer_secret@postgres:5432/llm_optimizer"
    )
    with pytest.raises(ValidationError, match="DATABASE_URL") as exc_info:
        Settings(**kwargs)
    assert "optimizer_secret" not in str(exc_info.value)

    kwargs = _valid_prod_kwargs()
    kwargs["db_echo"] = True
    with pytest.raises(ValidationError, match="db_echo"):
        Settings(**kwargs)


def test_production_rejects_wildcard_and_localhost_cors_unless_overridden() -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["cors_origins"] = ["*"]
    with pytest.raises(ValidationError, match="wildcard"):
        Settings(**kwargs)

    kwargs["cors_origins"] = ["https://*.example.com"]
    with pytest.raises(ValidationError, match="wildcard"):
        Settings(**kwargs)

    kwargs["cors_origins"] = ["http://localhost:3000"]
    with pytest.raises(ValidationError, match="localhost"):
        Settings(**kwargs)

    kwargs["cors_allow_localhost_in_production"] = True
    overridden = Settings(**kwargs)
    assert overridden.cors_origins == ["http://localhost:3000"]


def test_valid_production_and_dev_defaults_preserve_ollama_and_openai_disabled() -> None:
    prod = Settings(**_valid_prod_kwargs())
    assert prod.app_env == "production"
    assert prod.openai_enabled is False
    app = create_app(prod)
    assert app.state.settings.openai_enabled is False

    dev = Settings(app_env="development")
    assert dev.openai_enabled is False
    assert dev.routing_prefer_local is True
    assert dev.cors_origins == ["http://localhost:5173", "http://localhost:3000"]


async def test_production_disables_docs_and_system_info() -> None:
    prod_app = create_app(Settings(**_valid_prod_kwargs()))
    async with await create_test_client(prod_app) as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/api/v1/system/info"):
            resp = await client.get(path)
            assert resp.status_code == 404, f"Expected 404 for {path} in production"
            assert "database_target" not in resp.text
            assert "redis_target" not in resp.text


async def test_development_preserves_docs_and_system_info(build_unit_app) -> None:
    dev_app = build_unit_app()
    async with await create_test_client(dev_app) as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/api/v1/system/info"):
            resp = await client.get(path)
            assert resp.status_code == 200, f"Expected 200 for {path} in development"
