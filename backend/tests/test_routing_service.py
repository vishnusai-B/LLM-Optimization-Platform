from decimal import Decimal

from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import update

from app.core.config import Settings
from app.models import LLMProvider, ModelConfig
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.provider_health_service import mark_provider_unhealthy
from app.services.redis_service import RedisService
from app.services.routing_service import (
    RoutingError,
    estimate_request_complexity,
    is_auto_routing_requested,
    select_routed_model,
    select_routing_candidates,
)
from tests.conftest import FakeAsyncRedis


def _req(
    content: str,
    *,
    model: str = "auto",
    max_tokens: int | None = None,
    extra_turns: int = 0,
) -> ChatCompletionRequest:
    messages = [
        ChatMessage(
            role="user" if i % 2 == 0 else "assistant",
            content=f"Turn {i}",
        )
        for i in range(extra_turns)
    ]
    messages.append(ChatMessage(role="user", content=content))
    return ChatCompletionRequest(model=model, messages=messages, max_tokens=max_tokens)


def test_routing_settings_defaults_and_validation() -> None:
    defaults = Settings()
    assert defaults.routing_enabled is True
    assert defaults.routing_prefer_local is True
    assert defaults.routing_local_max_chars == 600
    assert defaults.routing_medium_max_chars == 4000
    assert defaults.routing_provider_cooldown_seconds == 60
    assert defaults.routing_auth_cooldown_seconds == 300
    assert defaults.routing_allow_cloud_fallback is False

    with pytest.raises(ValidationError):
        Settings(routing_local_max_chars=0)
    with pytest.raises(ValidationError):
        Settings(routing_local_max_chars=1000, routing_medium_max_chars=500)
    with pytest.raises(ValidationError):
        Settings(routing_provider_cooldown_seconds=0)
    with pytest.raises(ValidationError):
        Settings(routing_provider_cooldown_seconds=3601)
    with pytest.raises(ValidationError):
        Settings(routing_auth_cooldown_seconds=0)
    with pytest.raises(ValidationError):
        Settings(routing_auth_cooldown_seconds=86401)


def test_complexity_estimation_is_deterministic_and_explicit_bypass_helper() -> None:
    settings = Settings(routing_local_max_chars=100, routing_medium_max_chars=500)
    assert is_auto_routing_requested("auto") is True
    assert is_auto_routing_requested("  AUTO ") is True
    assert is_auto_routing_requested("gpt-4o-mini") is False

    short = _req("Hi!")
    assert estimate_request_complexity(short, settings=settings) == (
        "simple",
        estimate_request_complexity(short, settings=settings)[1],
    )
    assert estimate_request_complexity(short, settings=settings)[0] == "simple"

    medium = _req("x" * 150)
    assert estimate_request_complexity(medium, settings=settings)[0] == "medium"

    complex_req = _req("x" * 600)
    assert estimate_request_complexity(complex_req, settings=settings)[0] == "complex"

    # Unusual whitespace/punctuation handled safely
    unusual = _req("  ??? \n\t !@#  ")
    assert estimate_request_complexity(unusual, settings=settings)[0] == "simple"


async def test_routing_policy_tiers_with_openai_and_ollama(sqlite_session_factory) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    settings = Settings(
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-key"),
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
    )

    async with sqlite_session_factory() as session:
        # 1. Simple -> local qwen2.5:3b
        d_simple = await select_routed_model(session, body=_req("Hi"), settings=settings)
        assert d_simple.provider_name == "ollama"
        assert d_simple.model_name == "qwen2.5:3b"
        assert d_simple.tier == "local"

        # 2. Medium -> cheap gpt-4o-mini
        d_med = await select_routed_model(session, body=_req("x" * 150), settings=settings)
        assert d_med.provider_name == "openai"
        assert d_med.model_name == "gpt-4o-mini"
        assert d_med.tier == "cheap"

        # 3. Complex -> strong gpt-4o
        d_complex = await select_routed_model(session, body=_req("x" * 600), settings=settings)
        assert d_complex.provider_name == "openai"
        assert d_complex.model_name == "gpt-4o"
        assert d_complex.tier == "strong"


async def test_routing_without_openai_key_uses_local_model(sqlite_session_factory) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    settings = Settings(
        openai_api_key=None,
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
    )

    async with sqlite_session_factory() as session:
        # Even medium/complex requests fall back to eligible local model when OpenAI has no key
        d_med = await select_routed_model(session, body=_req("x" * 150), settings=settings)
        assert d_med.provider_name == "ollama"
        assert d_med.model_name == "qwen2.5:3b"


async def test_routing_ignores_inactive_and_enforces_context_and_disabled(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    settings = Settings(
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-key"),
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
    )

    async with sqlite_session_factory() as session:
        # 7. Context limit > 32768 excludes qwen2.5:3b (selects OpenAI when configured, or 503 without OpenAI)
        d_big_out = await select_routed_model(
            session,
            body=_req("Hi", max_tokens=32768),
            settings=settings,
        )
        assert d_big_out.provider_name == "openai"
        assert d_big_out.model_name == "gpt-4o"

        with pytest.raises(RoutingError) as ctx_exc:
            await select_routed_model(
                session,
                body=_req("Hi", max_tokens=32768),
                settings=Settings(openai_api_key=None),
            )
        assert ctx_exc.value.status_code == 503

        # 6. Inactive local model ignored -> falls back to cheap gpt-4o-mini
        await session.execute(
            update(ModelConfig)
            .where(ModelConfig.model_name == "qwen2.5:3b")
            .values(is_active=False)
        )
        await session.commit()
        d_no_local = await select_routed_model(session, body=_req("Hi"), settings=settings)
        assert d_no_local.model_name == "gpt-4o-mini"

        # 5. Inactive OpenAI provider -> no eligible models remain -> RoutingError
        await session.execute(
            update(LLMProvider).where(LLMProvider.name == "openai").values(is_active=False)
        )
        await session.commit()
        with pytest.raises(RoutingError) as exc_info:
            await select_routed_model(session, body=_req("Hi"), settings=settings)
        assert exc_info.value.status_code == 503

        # 9. Routing disabled -> RoutingError
        disabled_settings = Settings(routing_enabled=False)
        with pytest.raises(RoutingError) as disabled_exc:
            await select_routed_model(session, body=_req("Hi"), settings=disabled_settings)
        assert disabled_exc.value.status_code == 400


async def test_select_routing_candidates_health_and_cloud_fallback_policy(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    base_settings = Settings(
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-key"),
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
        routing_allow_cloud_fallback=False,
    )
    cloud_fallback_settings = Settings(
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-key"),
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
        routing_allow_cloud_fallback=True,
    )

    fake_redis = FakeAsyncRedis()
    redis_svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    async with sqlite_session_factory() as session:
        # 1. Healthy simple request with cloud fallback disabled -> only local candidate
        simple_local_only = await select_routing_candidates(
            session, body=_req("Hi"), settings=base_settings, redis_service=redis_svc
        )
        assert [c.model_name for c in simple_local_only] == ["qwen2.5:3b"]

        # 2. Healthy simple request with cloud fallback enabled -> local then cloud tiers
        simple_with_cloud = await select_routing_candidates(
            session, body=_req("Hi"), settings=cloud_fallback_settings, redis_service=redis_svc
        )
        assert [c.model_name for c in simple_with_cloud] == [
            "qwen2.5:3b",
            "gpt-4o-mini",
            "gpt-4o",
        ]

        # 3. Medium/complex requests include cheap/strong then local fallback
        med_candidates = await select_routing_candidates(
            session, body=_req("x" * 150), settings=base_settings, redis_service=redis_svc
        )
        assert [c.model_name for c in med_candidates] == [
            "gpt-4o-mini",
            "qwen2.5:3b",
            "gpt-4o",
        ]

        # 4. Unhealthy OpenAI -> medium/complex excludes OpenAI and selects local
        await mark_provider_unhealthy(redis_svc, "openai", 60)
        med_openai_down = await select_routing_candidates(
            session, body=_req("x" * 150), settings=base_settings, redis_service=redis_svc
        )
        assert [c.model_name for c in med_openai_down] == ["qwen2.5:3b"]

        # 5. Unhealthy Ollama -> simple blocked from paid cloud when allow_cloud_fallback=False
        fake_redis._store.clear()
        await mark_provider_unhealthy(redis_svc, "ollama", 60)
        with pytest.raises(RoutingError) as exc_info:
            await select_routing_candidates(
                session, body=_req("Hi"), settings=base_settings, redis_service=redis_svc
            )
        assert exc_info.value.status_code == 503

        # 6. Unhealthy Ollama -> simple falls back to cloud when explicitly allowed
        simple_ollama_down_cloud_ok = await select_routing_candidates(
            session,
            body=_req("Hi"),
            settings=cloud_fallback_settings,
            redis_service=redis_svc,
        )
        assert [c.model_name for c in simple_ollama_down_cloud_ok] == [
            "gpt-4o-mini",
            "gpt-4o",
        ]

        # 7. Redis outage fails open -> all providers treated as healthy
        failing_redis = RedisService.from_client(FakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]
        fail_open_candidates = await select_routing_candidates(
            session,
            body=_req("Hi"),
            settings=cloud_fallback_settings,
            redis_service=failing_redis,
        )
        assert [c.model_name for c in fail_open_candidates] == [
            "qwen2.5:3b",
            "gpt-4o-mini",
            "gpt-4o",
        ]


async def test_routing_prefer_local_false_and_deduplicated_health_checks_and_tie_breaking(
    sqlite_session_factory,
    monkeypatch,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    from sqlalchemy import select
    from app.services import routing_service

    # Add a custom-tier model and an equal-cost OpenAI model to verify tie-breaking & custom tiers
    async with sqlite_session_factory() as session:
        openai_provider = (
            await session.execute(select(LLMProvider).where(LLMProvider.name == "openai"))
        ).scalar_one()
        session.add_all(
            [
                ModelConfig(
                    provider_id=openai_provider.id,
                    model_name="gpt-4o-mini-alpha",
                    tier="cheap",
                    input_cost_per_1m=Decimal("0.150000"),
                    output_cost_per_1m=Decimal("0.600000"),
                    max_context_tokens=128000,
                    is_active=True,
                ),
                ModelConfig(
                    provider_id=openai_provider.id,
                    model_name="gpt-custom-tier",
                    tier="experimental",
                    input_cost_per_1m=Decimal("0.500000"),
                    output_cost_per_1m=Decimal("1.500000"),
                    max_context_tokens=128000,
                    is_active=True,
                ),
            ]
        )
        await session.commit()

    health_calls: list[str] = []

    async def _counting_health(redis_service, provider_name: str) -> bool:
        health_calls.append(provider_name)
        return True

    monkeypatch.setattr(routing_service, "is_provider_healthy", _counting_health)

    prefer_cloud_settings = Settings(
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-key"),
        routing_prefer_local=False,
        routing_allow_cloud_fallback=False,
        routing_local_max_chars=100,
        routing_medium_max_chars=500,
    )

    async with sqlite_session_factory() as session:
        candidates = await select_routing_candidates(
            session, body=_req("Hi"), settings=prefer_cloud_settings
        )

    # 1. routing_prefer_local=False selects cheap cloud primary even with allow_cloud_fallback=False
    # 2. Equal-cost cheap models tie-break deterministically by model_name ("gpt-4o-mini" < "gpt-4o-mini-alpha")
    # 3. Custom-tier model ("gpt-custom-tier") is appended after standard tiers
    assert [c.model_name for c in candidates] == [
        "gpt-4o-mini",
        "gpt-4o-mini-alpha",
        "qwen2.5:3b",
        "gpt-4o",
        "gpt-custom-tier",
    ]
    assert candidates[-1].reason == "simple_fallback_experimental"

    # 4. Each distinct provider is checked exactly once despite multiple OpenAI models
    assert sorted(health_calls) == ["ollama", "openai"]
