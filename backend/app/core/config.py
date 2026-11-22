from decimal import Decimal
from functools import lru_cache
import ipaddress
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_ALLOWED_JWT_ALGORITHMS = {"HS256", "HS384", "HS512"}
# Semantic cache pgvector schema (0006_semantic_cache_768_dim) is fixed at 768 dimensions;
# changing this later requires a dedicated Alembic migration.
SEMANTIC_CACHE_EMBEDDING_DIM = 768


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "LLM Cost Optimizer"
    app_version: str = "0.2.0"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = (
        "postgresql+asyncpg://optimizer:optimizer_secret@localhost:5432/llm_optimizer"
    )
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: int = Field(default=30, ge=1, le=120)
    db_echo: bool = False

    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout: float = Field(default=5.0, gt=0.0, le=60.0)

    openai_enabled: bool = False
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    ollama_base_url: str = "http://host.docker.internal:11434/v1"
    ollama_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    ollama_models: list[str] = ["qwen2.5:3b"]
    ollama_embedding_model: str = "nomic-embed-text"
    default_baseline_model: str = "gpt-4o"
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024, le=104_857_600)

    routing_enabled: bool = True
    routing_prefer_local: bool = True
    routing_local_max_chars: int = Field(default=600, ge=1, le=100_000)
    routing_medium_max_chars: int = Field(default=4000, ge=1, le=500_000)
    routing_provider_cooldown_seconds: int = Field(default=60, ge=1, le=3600)
    routing_auth_cooldown_seconds: int = Field(default=300, ge=1, le=86400)
    routing_allow_cloud_fallback: bool = False

    rate_limit_enabled: bool = True
    rate_limit_chat_per_api_key_per_minute: int = Field(default=60, ge=1, le=100_000)
    rate_limit_chat_per_user_per_minute: int = Field(default=120, ge=1, le=100_000)
    rate_limit_login_per_ip_per_minute: int = Field(default=20, ge=1, le=10_000)
    rate_limit_register_per_ip_per_hour: int = Field(default=10, ge=1, le=10_000)
    rate_limit_trusted_proxies: list[str] = ["127.0.0.1", "::1"]
    rate_limit_trust_forwarded_headers: bool = False

    quota_enabled: bool = True
    quota_daily_usd_per_user: Decimal | None = Field(
        default=None, ge=Decimal("0"), le=Decimal("1000000")
    )
    quota_monthly_usd_per_user: Decimal | None = Field(
        default=None, ge=Decimal("0"), le=Decimal("10000000")
    )
    quota_daily_usd_per_api_key: Decimal | None = Field(
        default=None, ge=Decimal("0"), le=Decimal("1000000")
    )
    quota_lease_seconds: int = Field(default=60, ge=10, le=3600)
    quota_lock_ttl_ms: int = Field(default=5000, ge=500, le=60000)
    quota_default_estimated_output_tokens: int = Field(default=1024, ge=1, le=32768)

    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=1440)

    cache_enabled: bool = True
    semantic_cache_enabled: bool = True
    exact_cache_ttl_seconds: int = Field(default=3600, ge=1, le=2_592_000)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=1, le=2_592_000)
    semantic_cache_similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = SEMANTIC_CACHE_EMBEDDING_DIM

    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    cors_allow_localhost_in_production: bool = False

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        upper = v.strip().upper()
        if upper not in _VALID_LOG_LEVELS:
            raise ValueError(f"log_level must be one of {_VALID_LOG_LEVELS}")
        return upper

    @field_validator("database_url", "redis_url", "openai_base_url", "ollama_base_url", "embedding_model", "ollama_embedding_model")
    @classmethod
    def validate_non_empty_url(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Setting must not be empty")
        return v.strip()

    @field_validator("openai_api_key", "jwt_secret_key", mode="before")
    @classmethod
    def empty_key_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("jwt_algorithm")
    @classmethod
    def validate_jwt_algorithm(cls, v: str) -> str:
        upper = v.strip().upper()
        if upper not in _ALLOWED_JWT_ALGORITHMS:
            raise ValueError(f"jwt_algorithm must be one of {_ALLOWED_JWT_ALGORITHMS}")
        return upper

    @field_validator("embedding_dimensions")
    @classmethod
    def validate_embedding_dimensions(cls, v: int) -> int:
        if v != SEMANTIC_CACHE_EMBEDDING_DIM:
            raise ValueError(
                f"embedding_dimensions must equal {SEMANTIC_CACHE_EMBEDDING_DIM} "
                "for the current database schema; changing dimensions requires a dedicated migration"
            )
        return v

    @field_validator(
        "quota_daily_usd_per_user",
        "quota_monthly_usd_per_user",
        "quota_daily_usd_per_api_key",
        mode="before",
    )
    @classmethod
    def empty_quota_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator(
        "quota_daily_usd_per_user",
        "quota_monthly_usd_per_user",
        "quota_daily_usd_per_api_key",
    )
    @classmethod
    def validate_quota_lua_safe_precision(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        micros = int((v * Decimal("100000000")).to_integral_value())
        if micros > 9_007_199_254_740_991:
            raise ValueError("Quota amount exceeds safe integer precision range")
        return v

    @field_validator("rate_limit_trusted_proxies")
    @classmethod
    def validate_trusted_proxies(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for entry in v:
            candidate = entry.strip()
            if not candidate or "*" in candidate:
                raise ValueError(
                    "rate_limit_trusted_proxies entries must be explicit IP addresses or CIDRs"
                )
            try:
                if "/" in candidate:
                    net = ipaddress.ip_network(candidate, strict=False)
                    if net.prefixlen == 0:
                        raise ValueError(
                            "rate_limit_trusted_proxies must not contain catch-all networks"
                        )
                    cleaned.append(str(net))
                else:
                    cleaned.append(str(ipaddress.ip_address(candidate)))
            except ValueError as exc:
                raise ValueError(
                    "rate_limit_trusted_proxies contains an invalid IP or CIDR"
                ) from exc
        return cleaned

    @model_validator(mode="after")
    def validate_routing_and_production_settings(self) -> "Settings":
        if self.routing_medium_max_chars < self.routing_local_max_chars:
            raise ValueError(
                "routing_medium_max_chars must be >= routing_local_max_chars"
            )

        if self.app_env.strip().lower() == "production":
            jwt_secret = (
                self.jwt_secret_key.get_secret_value().strip()
                if self.jwt_secret_key is not None
                else ""
            )
            if not jwt_secret:
                raise ValueError(
                    "JWT_SECRET_KEY must be configured when APP_ENV=production"
                )
            if len(jwt_secret) < 32:
                raise ValueError(
                    "JWT_SECRET_KEY must be at least 32 characters when APP_ENV=production"
                )

            parsed_db = urlparse(self.database_url)
            if parsed_db.password == "optimizer_secret":
                raise ValueError(
                    "DATABASE_URL must not use the default insecure password in production"
                )

            if self.db_echo:
                raise ValueError("db_echo must be False when APP_ENV=production")

            if not self.cors_origins:
                raise ValueError(
                    "CORS_ORIGINS must be explicitly configured when APP_ENV=production"
                )
            for origin in self.cors_origins:
                cleaned = origin.strip().lower()
                if not cleaned or "*" in cleaned:
                    raise ValueError(
                        "CORS_ORIGINS must not contain wildcard origins when APP_ENV=production"
                    )
                host = (urlparse(cleaned).hostname or "").lower()
                if (
                    host in {"localhost", "127.0.0.1", "::1"}
                    and not self.cors_allow_localhost_in_production
                ):
                    raise ValueError(
                        "CORS_ORIGINS must not contain localhost origins in production "
                        "unless cors_allow_localhost_in_production=True"
                    )

            if (
                self.rate_limit_trust_forwarded_headers
                and not self.rate_limit_trusted_proxies
            ):
                raise ValueError(
                    "rate_limit_trusted_proxies must be explicitly configured when "
                    "forwarded headers are enabled in production"
                )

        return self

    def safe_database_target(self) -> str:
        """Return host:port/db without exposing credentials."""
        parsed = urlparse(self.database_url)
        host = parsed.hostname or "unknown"
        port = f":{parsed.port}" if parsed.port else ""
        db = parsed.path or ""
        return f"{host}{port}{db}"

    def safe_redis_target(self) -> str:
        """Return host:port/db without exposing credentials."""
        parsed = urlparse(self.redis_url)
        host = parsed.hostname or "unknown"
        port = f":{parsed.port}" if parsed.port else ""
        db = parsed.path or ""
        return f"{host}{port}{db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
