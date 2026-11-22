from decimal import Decimal

from sqlalchemy import select

from app.models import APIRequest, CostRecord, LLMProvider, ModelConfig, UsageRecord


async def test_core_models_and_relationships(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as session:
        provider = LLMProvider(
            name="openai",
            provider_type="openai_compatible",
            base_url="https://api.openai.com/v1",
            api_key_env_var="OPENAI_API_KEY",
        )
        session.add(provider)
        await session.flush()

        model_cfg = ModelConfig(
            provider_id=provider.id,
            model_name="gpt-4o-mini",
            tier="cheap",
            input_cost_per_1m=Decimal("0.15"),
            output_cost_per_1m=Decimal("0.60"),
        )
        session.add(model_cfg)
        await session.flush()

        req = APIRequest(
            request_id="req_test_001",
            client_key_hash="a" * 64,
            model_requested="auto",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=120,
        )
        session.add(req)
        await session.flush()

        usage = UsageRecord(
            api_request_id=req.id,
            provider_id=provider.id,
            model_config_id=model_cfg.id,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
        cost = CostRecord(
            api_request_id=req.id,
            actual_cost_usd=Decimal("0.00004500"),
            baseline_cost_usd=Decimal("0.00075000"),
            savings_usd=Decimal("0.00070500"),
        )
        session.add_all([usage, cost])
        await session.commit()

        saved_req = (
            await session.execute(select(APIRequest).where(APIRequest.request_id == "req_test_001"))
        ).scalar_one()
        assert saved_req.client_key_hash == "a" * 64
