from decimal import Decimal
import asyncio
import logging
from pathlib import Path
import uuid

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, LLMProvider, ModelConfig, UsageRecord
from app.services.cost_service import (
    calculate_token_cost,
    compute_cost_breakdown,
    resolve_baseline_pricing,
    resolve_model_pricing,
)
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.request_logger import (
    PersistenceError,
    record_cache_hit,
    record_successful_completion,
)
from tests.conftest import create_test_client, seed_test_api_key


def _make_model_cfg(
    *,
    model_name: str,
    input_rate: str,
    output_rate: str,
) -> ModelConfig:
    return ModelConfig(
        id=uuid.uuid4(),
        provider_id=uuid.uuid4(),
        model_name=model_name,
        tier="cheap" if "mini" in model_name else "strong",
        input_cost_per_1m=Decimal(input_rate),
        output_cost_per_1m=Decimal(output_rate),
        max_context_tokens=128000,
        is_active=True,
    )


def test_decimal_cost_and_subcent_precision() -> None:
    mini = _make_model_cfg(
        model_name="gpt-4o-mini",
        input_rate="0.150000",
        output_rate="0.600000",
    )
    # 1 input token at $0.15/1M = $0.00000015 -> preserved at 8 decimal places
    in_cost, out_cost, total = calculate_token_cost(mini, 1, 0)
    assert in_cost == Decimal("0.00000015")
    assert out_cost == Decimal("0.00000000")
    assert total == Decimal("0.00000015")

    # 1,000 input + 500 output: (1000*0.15 + 500*0.60) / 1_000_000 = 0.00045000
    in_cost, out_cost, total = calculate_token_cost(mini, 1000, 500)
    assert in_cost == Decimal("0.00015000")
    assert out_cost == Decimal("0.00030000")
    assert total == Decimal("0.00045000")


def test_baseline_savings_and_zero_baseline_behavior() -> None:
    mini = _make_model_cfg(
        model_name="gpt-4o-mini", input_rate="0.150000", output_rate="0.600000"
    )
    strong = _make_model_cfg(
        model_name="gpt-4o", input_rate="2.500000", output_rate="10.000000"
    )
    calc = compute_cost_breakdown(
        actual_model=mini,
        baseline_model=strong,
        input_tokens=1000,
        output_tokens=500,
    )
    assert calc.actual_cost_usd == Decimal("0.00045000")
    assert calc.baseline_cost_usd == Decimal("0.00750000")
    assert calc.savings_usd == Decimal("0.00705000")
    assert calc.savings_pct == Decimal("94.00")

    # Missing baseline -> preserve actual cost, NULL baseline & NULL savings (no fabricated savings)
    no_base = compute_cost_breakdown(
        actual_model=mini,
        baseline_model=None,
        input_tokens=1000,
        output_tokens=500,
    )
    assert no_base.actual_cost_usd == Decimal("0.00045000")
    assert no_base.baseline_cost_usd is None
    assert no_base.savings_usd is None
    assert no_base.savings_pct is None

    # Zero tokens -> genuine zero baseline & savings (distinct from None)
    zero_tok = compute_cost_breakdown(
        actual_model=mini,
        baseline_model=strong,
        input_tokens=0,
        output_tokens=0,
    )
    assert zero_tok.baseline_cost_usd == Decimal("0.00000000")
    assert zero_tok.savings_usd == Decimal("0.00000000")
    assert zero_tok.savings_pct == Decimal("0.00")


def test_negative_tokens_rejected() -> None:
    mini = _make_model_cfg(
        model_name="gpt-4o-mini", input_rate="0.150000", output_rate="0.600000"
    )
    with pytest.raises(ValueError, match="non-negative"):
        calculate_token_cost(mini, -1, 10)
    with pytest.raises(ValueError, match="non-negative"):
        calculate_token_cost(mini, 10, -1)


async def test_idempotent_pricing_seed_preserves_manual_edits(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_default_pricing(sqlite_session_factory)

    async with sqlite_session_factory() as session:
        providers = (await session.execute(select(LLMProvider))).scalars().all()
        models = (await session.execute(select(ModelConfig))).scalars().all()
        assert len(providers) == 1
        assert len(models) == 2

        mini = next(m for m in models if m.model_name == "gpt-4o-mini")
        mini.input_cost_per_1m = Decimal("0.999000")
        await session.commit()

    # Re-seeding must NOT overwrite manually edited price
    await seed_default_pricing(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        mini_after = (
            await session.execute(
                select(ModelConfig).where(ModelConfig.model_name == "gpt-4o-mini")
            )
        ).scalar_one()
        assert mini_after.input_cost_per_1m == Decimal("0.999000")


async def test_deterministic_snapshot_resolution_without_fuzzy_matching(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        provider = (await session.execute(select(LLMProvider))).scalar_one()

        # Snapshot resolves to gpt-4o-mini
        resolved_snap = await resolve_model_pricing(
            session,
            provider_id=provider.id,
            model_used="gpt-4o-mini-2024-07-18",
            model_requested="gpt-4o-mini-2024-07-18",
        )
        assert resolved_snap is not None
        assert resolved_snap.model_name == "gpt-4o-mini"

        # Exact gpt-4o never matches gpt-4o-mini
        resolved_strong = await resolve_model_pricing(
            session,
            provider_id=provider.id,
            model_used="gpt-4o",
            model_requested="gpt-4o",
        )
        assert resolved_strong is not None
        assert resolved_strong.model_name == "gpt-4o"

        # Unknown non-date suffix never fuzzy-matches gpt-4o
        resolved_unknown = await resolve_model_pricing(
            session,
            provider_id=provider.id,
            model_used="gpt-4o-custom",
            model_requested="gpt-4o-custom",
        )
        assert resolved_unknown is None


async def test_missing_actual_pricing_saves_request_and_usage_only(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    calc = await record_successful_completion(
        sqlite_session_factory,
        request_id="req_unknown_model",
        provider_name="openai",
        model_requested="gpt-5-preview",
        model_used="gpt-5-preview",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        latency_ms=42,
        baseline_model_name="gpt-4o",
    )
    assert calc is None

    async with sqlite_session_factory() as session:
        reqs = (await session.execute(select(APIRequest))).scalars().all()
        usages = (await session.execute(select(UsageRecord))).scalars().all()
        costs = (await session.execute(select(CostRecord))).scalars().all()

    assert len(reqs) == 1
    assert len(usages) == 1
    assert usages[0].total_tokens == 150
    assert len(costs) == 0


async def test_chat_endpoint_persists_usage_and_cost_without_secrets_or_prompts(
    sqlite_session_factory, caplog
) -> None:
    await seed_default_pricing(sqlite_session_factory)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "SECRET_COMPLETION_BODY"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 100,
                    "total_tokens": 300,
                },
            },
        )

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-very-secret-key"),
    )
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="c1@example.com")
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with caplog.at_level(logging.INFO):
        try:
            async with await create_test_client(app) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "user", "content": "SECRET_USER_PROMPT_TEXT"}
                        ],
                    },
                )
        finally:
            await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert "sk-very-secret-key" not in caplog.text
    assert "SECRET_USER_PROMPT_TEXT" not in caplog.text
    assert "SECRET_COMPLETION_BODY" not in caplog.text

    async with sqlite_session_factory() as session:
        req = (await session.execute(select(APIRequest))).scalar_one()
        usage = (await session.execute(select(UsageRecord))).scalar_one()
        cost = (await session.execute(select(CostRecord))).scalar_one()

    assert req.model_requested == "gpt-4o-mini"
    assert req.model_used == "gpt-4o-mini-2024-07-18"
    assert req.status_code == 200
    assert usage.input_tokens == 200
    assert usage.output_tokens == 100
    assert usage.total_tokens == 300
    # actual: (200*0.15 + 100*0.60)/1M = 0.00009000
    assert cost.actual_cost_usd == Decimal("0.00009000")
    # baseline gpt-4o: (200*2.50 + 100*10.00)/1M = 0.00150000
    assert cost.baseline_cost_usd == Decimal("0.00150000")
    assert cost.savings_usd == Decimal("0.00141000")


@pytest.mark.parametrize("error_mode", ["401", "429", "timeout"])
async def test_failed_upstream_creates_only_api_request(
    sqlite_session_factory, error_mode: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if error_mode == "401":
            return httpx.Response(status_code=401, json={"error": {"message": "bad key"}})
        if error_mode == "429":
            return httpx.Response(status_code=429, json={"error": {"message": "rate limit"}})
        raise httpx.ReadTimeout("timeout", request=request)

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
    )
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email=f"fail-{error_mode}@example.com"
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    expected_status = {"401": 502, "429": 429, "timeout": 504}[error_mode]
    assert resp.status_code == expected_status

    async with sqlite_session_factory() as session:
        reqs = (await session.execute(select(APIRequest))).scalars().all()
        usages = (await session.execute(select(UsageRecord))).scalars().all()
        costs = (await session.execute(select(CostRecord))).scalars().all()

    assert len(reqs) == 1
    assert reqs[0].status_code == expected_status
    assert reqs[0].model_used is None
    assert len(usages) == 0
    assert len(costs) == 0


async def test_persistence_rollback_and_sanitized_error(
    sqlite_session_factory, monkeypatch
) -> None:
    await seed_default_pricing(sqlite_session_factory)

    orig_commit = AsyncSession.commit

    async def failing_commit(self: AsyncSession) -> None:
        raise RuntimeError("Simulated DB commit failure")

    monkeypatch.setattr(AsyncSession, "commit", failing_commit)

    with pytest.raises(PersistenceError):
        await record_successful_completion(
            sqlite_session_factory,
            request_id="req_rollback_test",
            provider_name="openai",
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            latency_ms=10,
            baseline_model_name="gpt-4o",
        )

    monkeypatch.setattr(AsyncSession, "commit", orig_commit)

    # Verify rollback left zero APIRequest, UsageRecord, or CostRecord rows
    async with sqlite_session_factory() as session:
        assert len((await session.execute(select(APIRequest))).scalars().all()) == 0
        assert len((await session.execute(select(UsageRecord))).scalars().all()) == 0
        assert len((await session.execute(select(CostRecord))).scalars().all()) == 0


async def test_endpoint_returns_500_not_provider_error_on_persistence_failure(
    sqlite_session_factory, monkeypatch
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async def boom(*args, **kwargs):
        raise PersistenceError("DB down")

    monkeypatch.setattr("app.api.chat.record_successful_completion", boom)

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
    )
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="c3@example.com")
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == 500
    assert "persist usage telemetry" in body["error"]["message"]
    assert "DB down" not in resp.text


async def test_concurrent_pricing_seeding_safe(sqlite_session_factory) -> None:
    await asyncio.gather(
        seed_default_pricing(sqlite_session_factory),
        seed_default_pricing(sqlite_session_factory),
        seed_default_pricing(sqlite_session_factory),
        seed_default_pricing(sqlite_session_factory),
    )

    async with sqlite_session_factory() as session:
        providers = (await session.execute(select(LLMProvider))).scalars().all()
        models = (await session.execute(select(ModelConfig))).scalars().all()

    assert len(providers) == 1
    assert len(models) == 2


async def test_missing_baseline_model_through_chat_endpoint_stores_null(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        strong = (
            await session.execute(
                select(ModelConfig).where(ModelConfig.model_name == "gpt-4o")
            )
        ).scalar_one()
        await session.delete(strong)
        await session.commit()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-nobase",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
            },
        )

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
    )
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="c4@example.com")
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 200
    async with sqlite_session_factory() as session:
        cost = (await session.execute(select(CostRecord))).scalar_one()

    assert cost.actual_cost_usd == Decimal("0.00009000")
    assert cost.baseline_cost_usd is None
    assert cost.savings_usd is None


async def test_genuine_zero_baseline_stores_zero_not_null(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    calc = await record_successful_completion(
        sqlite_session_factory,
        request_id="req_zero_tokens",
        provider_name="openai",
        model_requested="gpt-4o-mini",
        model_used="gpt-4o-mini",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        latency_ms=5,
        baseline_model_name="gpt-4o",
    )
    assert calc is not None
    assert calc.baseline_cost_usd == Decimal("0.00000000")

    async with sqlite_session_factory() as session:
        cost = (await session.execute(select(CostRecord))).scalar_one()

    assert cost.actual_cost_usd == Decimal("0.00000000")
    assert cost.baseline_cost_usd == Decimal("0.00000000")
    assert cost.savings_usd == Decimal("0.00000000")


async def test_failed_request_logging_db_error_still_returns_provider_error(
    sqlite_session_factory, monkeypatch
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": {"message": "rate limit"}})

    async def broken_fail_logger(*args, **kwargs):
        raise PersistenceError("DB unreachable")

    monkeypatch.setattr("app.api.chat.record_failed_request", broken_fail_logger)

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
    )
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="c5@example.com")
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "provider_rate_limited"
    assert "DB unreachable" not in resp.text


def test_alembic_migration_chain_includes_nullable_baseline_savings() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    revisions = [rev.revision for rev in script.walk_revisions()]
    assert revisions[-2:] == ["0002_nullable_baseline_savings", "0001_initial_schema"]


async def test_resolve_baseline_pricing_cross_provider_and_deterministic(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    async with sqlite_session_factory() as session:
        ollama = (
            await session.execute(select(LLMProvider).where(LLMProvider.name == "ollama"))
        ).scalar_one()
        openai = (
            await session.execute(select(LLMProvider).where(LLMProvider.name == "openai"))
        ).scalar_one()

        # 1. Resolves gpt-4o across providers when preferred_provider_id is Ollama
        resolved = await resolve_baseline_pricing(
            session,
            baseline_model_name="gpt-4o",
            preferred_provider_id=ollama.id,
        )
        assert resolved is not None
        assert resolved.provider_id == openai.id
        assert resolved.model_name == "gpt-4o"

        # Preserves snapshot-date stripping across providers
        resolved_snap = await resolve_baseline_pricing(
            session,
            baseline_model_name="gpt-4o-2024-08-06",
            preferred_provider_id=ollama.id,
        )
        assert resolved_snap is not None
        assert resolved_snap.provider_id == openai.id

        # 2. Add another active provider with gpt-4o -> OpenAI still preferred
        alt_provider = LLMProvider(
            name="azure-openai",
            provider_type="openai_compatible",
            base_url="https://azure.example.local/v1",
            api_key_env_var="AZURE_API_KEY",
            is_active=True,
        )
        session.add(alt_provider)
        await session.flush()
        session.add(
            ModelConfig(
                provider_id=alt_provider.id,
                model_name="gpt-4o",
                tier="strong",
                input_cost_per_1m=Decimal("9.000000"),
                output_cost_per_1m=Decimal("18.000000"),
                max_context_tokens=128000,
                is_active=True,
            )
        )
        await session.commit()

        preferred_openai = await resolve_baseline_pricing(
            session,
            baseline_model_name="gpt-4o",
            preferred_provider_id=ollama.id,
        )
        assert preferred_openai is not None
        assert preferred_openai.provider_id == openai.id

        # 3. Inactive OpenAI is ignored -> deterministically falls back to active azure-openai
        openai.is_active = False
        await session.commit()
        fallback_active = await resolve_baseline_pricing(
            session,
            baseline_model_name="gpt-4o",
            preferred_provider_id=ollama.id,
        )
        assert fallback_active is not None
        assert fallback_active.provider_id == alt_provider.id

        # 4. Inactive all providers or missing model -> returns None
        alt_provider.is_active = False
        await session.commit()
        assert (
            await resolve_baseline_pricing(
                session,
                baseline_model_name="gpt-4o",
                preferred_provider_id=ollama.id,
            )
            is None
        )
        assert (
            await resolve_baseline_pricing(
                session,
                baseline_model_name="nonexistent-baseline",
                preferred_provider_id=ollama.id,
            )
            is None
        )


async def test_ollama_completion_and_cache_hits_record_baseline_and_savings(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, api_key, _ = await seed_test_api_key(
        sqlite_session_factory, email="ollama-baseline@example.com"
    )

    # 1. Successful Ollama completion (1000 in + 500 out) -> baseline $0.00750000
    calc_live = await record_successful_completion(
        sqlite_session_factory,
        request_id="req_ollama_live_1",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
        latency_ms=42,
        baseline_model_name="gpt-4o",
    )
    assert calc_live is not None
    assert calc_live.actual_cost_usd == Decimal("0.00000000")
    assert calc_live.baseline_cost_usd == Decimal("0.00750000")
    assert calc_live.savings_usd == Decimal("0.00750000")

    # 2. Ollama exact cache hit -> actual $0, baseline $0.00750000, savings $0.00750000
    calc_exact = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_ollama_exact_1",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=3,
        baseline_model_name="gpt-4o",
        cache_type="exact",
    )
    assert calc_exact.actual_cost_usd == Decimal("0.00000000")
    assert calc_exact.baseline_cost_usd == Decimal("0.00750000")
    assert calc_exact.savings_usd == Decimal("0.00750000")

    # 3. Ollama semantic cache hit -> actual $0, baseline $0.00750000, savings $0.00750000
    calc_semantic = await record_cache_hit(
        sqlite_session_factory,
        request_id="req_ollama_semantic_1",
        api_key_id=api_key.id,
        provider_name="ollama",
        model_requested="auto",
        model_used="qwen2.5:3b",
        cached_input_tokens=1000,
        cached_output_tokens=500,
        latency_ms=12,
        baseline_model_name="gpt-4o",
        cache_type="semantic",
    )
    assert calc_semantic.actual_cost_usd == Decimal("0.00000000")
    assert calc_semantic.baseline_cost_usd == Decimal("0.00750000")
    assert calc_semantic.savings_usd == Decimal("0.00750000")

    async with sqlite_session_factory() as session:
        costs = (await session.execute(select(CostRecord))).scalars().all()
        assert len(costs) == 3
        assert all(c.actual_cost_usd == Decimal("0.00000000") for c in costs)
        assert all(c.baseline_cost_usd == Decimal("0.00750000") for c in costs)
        assert all(c.savings_usd == Decimal("0.00750000") for c in costs)
