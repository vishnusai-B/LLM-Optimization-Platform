from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import LLMProvider, ModelConfig

_DEFAULT_OPENAI_MODELS: tuple[dict[str, object], ...] = (
    {
        "model_name": "gpt-4o-mini",
        "tier": "cheap",
        "input_cost_per_1m": Decimal("0.150000"),
        "output_cost_per_1m": Decimal("0.600000"),
        "max_context_tokens": 128000,
    },
    {
        "model_name": "gpt-4o",
        "tier": "strong",
        "input_cost_per_1m": Decimal("2.500000"),
        "output_cost_per_1m": Decimal("10.000000"),
        "max_context_tokens": 128000,
    },
)

_DEFAULT_OLLAMA_MODELS: tuple[dict[str, object], ...] = (
    {
        "model_name": "qwen2.5:3b",
        "tier": "local",
        "input_cost_per_1m": Decimal("0.000000"),
        "output_cost_per_1m": Decimal("0.000000"),
        "max_context_tokens": 32768,
    },
)


def _dialect_insert(session: AsyncSession, model: type):
    dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
    if dialect == "sqlite":
        return sqlite_insert(model)
    return pg_insert(model)


async def _seed_provider_and_models(
    session: AsyncSession,
    *,
    name: str,
    provider_type: str,
    base_url: str,
    api_key_env_var: str,
    models: tuple[dict[str, object], ...],
) -> None:
    provider_stmt = (
        _dialect_insert(session, LLMProvider)
        .values(
            name=name,
            provider_type=provider_type,
            base_url=base_url.rstrip("/"),
            api_key_env_var=api_key_env_var,
            is_active=True,
        )
        .on_conflict_do_nothing(index_elements=["name"])
    )
    await session.execute(provider_stmt)

    provider = (
        await session.execute(select(LLMProvider).where(LLMProvider.name == name))
    ).scalar_one()

    for spec in models:
        model_stmt = (
            _dialect_insert(session, ModelConfig)
            .values(
                provider_id=provider.id,
                model_name=str(spec["model_name"]),
                tier=str(spec["tier"]),
                input_cost_per_1m=spec["input_cost_per_1m"],
                output_cost_per_1m=spec["output_cost_per_1m"],
                max_context_tokens=int(spec["max_context_tokens"]),  # type: ignore[arg-type]
                is_active=True,
            )
            .on_conflict_do_nothing(index_elements=["provider_id", "model_name"])
        )
        await session.execute(model_stmt)


async def seed_default_pricing(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    openai_base_url: str = "https://api.openai.com/v1",
) -> None:
    """Concurrency-safe, idempotent seed for default OpenAI provider and pricing.

    Uses ON CONFLICT DO NOTHING so concurrent workers never fail with
    IntegrityError or overwrite existing manually configured rows.
    """
    async with session_factory() as session:
        await _seed_provider_and_models(
            session,
            name="openai",
            provider_type="openai_compatible",
            base_url=openai_base_url,
            api_key_env_var="OPENAI_API_KEY",
            models=_DEFAULT_OPENAI_MODELS,
        )
        await session.commit()


async def seed_ollama_pricing(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    ollama_base_url: str = "http://host.docker.internal:11434/v1",
) -> None:
    """Concurrency-safe, idempotent seed for default Ollama provider and local models."""
    async with session_factory() as session:
        await _seed_provider_and_models(
            session,
            name="ollama",
            provider_type="ollama",
            base_url=ollama_base_url,
            api_key_env_var="",
            models=_DEFAULT_OLLAMA_MODELS,
        )
        await session.commit()
