import httpx
from pydantic import SecretStr
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest
from app.services.pricing_seed import seed_default_pricing, seed_ollama_pricing
from app.services.redis_service import RedisService
from app.services.routing_service import select_routing_candidates
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def test_default_settings_disable_openai_and_keep_local_ollama() -> None:
    settings = Settings(openai_api_key=None)
    assert settings.openai_enabled is False
    assert settings.routing_prefer_local is True
    assert settings.routing_allow_cloud_fallback is False
    assert "qwen2.5:3b" in settings.ollama_models
    assert settings.ollama_embedding_model == "nomic-embed-text"

    app = create_app(settings)
    assert app.state.settings.openai_enabled is False


async def test_routing_never_selects_openai_when_disabled(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)

    # Even if an API key and cloud fallback flag are present, openai_enabled=False blocks OpenAI.
    settings = Settings(
        openai_enabled=False,
        openai_api_key=SecretStr("sk-should-not-be-used"),
        routing_enabled=True,
        routing_prefer_local=False,
        routing_allow_cloud_fallback=True,
        ollama_models=["qwen2.5:3b"],
    )
    body = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="x" * 5000)],
    )
    async with sqlite_session_factory() as session:
        candidates = await select_routing_candidates(
            session,
            body=body,
            settings=settings,
        )
    assert len(candidates) == 1
    assert candidates[0].provider_name == "ollama"
    assert candidates[0].model_name == "qwen2.5:3b"


async def test_ollama_failure_does_not_fallback_to_openai_and_explicit_openai_blocked(
    sqlite_session_factory,
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    await seed_ollama_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "mock.openai.local" in str(request.url):
            raise AssertionError("OpenAI must never be called when openai_enabled=False")
        return httpx.Response(status_code=503, json={"error": "ollama down"})

    settings = Settings(
        app_env="development",
        openai_enabled=False,
        openai_api_key=SecretStr("sk-should-not-be-used"),
        openai_base_url="https://mock.openai.local/v1",
        ollama_base_url="http://mock.ollama.local/v1",
        ollama_models=["qwen2.5:3b"],
        routing_enabled=True,
        routing_prefer_local=True,
        routing_allow_cloud_fallback=True,
        cache_enabled=False,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis())  # type: ignore[arg-type]

    async with await create_test_client(app) as client:
        # 1. Auto routing hits Ollama and fails without calling OpenAI
        r_auto = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r_auto.status_code == 502

        # 2. Explicit OpenAI model is blocked before any HTTP call
        r_openai = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r_openai.status_code == 503

    assert all("mock.ollama.local" in u for u in seen_urls)
    assert not any("mock.openai.local" in u for u in seen_urls)

    async with sqlite_session_factory() as session:
        reqs = (await session.execute(select(APIRequest))).scalars().all()
        assert len(reqs) == 1
        assert reqs[0].model_requested == "auto"
        assert reqs[0].status_code == 502
