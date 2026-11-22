import json

import httpx
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.providers import (
    BaseProviderAdapter,
    OpenAIProviderAdapter,
    ProviderAuthError,
    ProviderCompletionResponse,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnsupportedError,
    ProviderUpstreamError,
)


def test_semantic_cache_enabled_independent_of_exact_cache() -> None:
    defaults = Settings()
    assert defaults.cache_enabled is True
    assert defaults.semantic_cache_enabled is True

    only_exact = Settings(semantic_cache_enabled=False)
    assert only_exact.cache_enabled is True
    assert only_exact.semantic_cache_enabled is False


async def test_embedding_success_and_request_payload() -> None:
    captured: dict[str, object] = {}
    expected_vec = [0.01] * 768

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={"data": [{"index": 0, "embedding": expected_vec}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
            base_url="https://mock.openai.local/v1",
        )
        vec = await adapter.create_embedding(
            text="Capital of Japan?",
            model="text-embedding-3-small",
            dimensions=768,
        )

    assert captured["url"] == "https://mock.openai.local/v1/embeddings"
    assert captured["auth"] == "Bearer sk-mock-secret"
    assert captured["payload"] == {
        "input": "Capital of Japan?",
        "model": "text-embedding-3-small",
        "dimensions": 768,
    }
    assert len(vec) == 768
    assert vec == expected_vec


@pytest.mark.parametrize(
    "response_body",
    [
        {"data": []},
        {"data": [{}]},
        {},
        {"data": [{"embedding": [0.1] * 767}]},
        {"data": [{"embedding": [0.1] * 769}]},
        {"data": [{"embedding": ["bad"] * 768}]},
        {"data": [{"embedding": [True] * 768}]},
        {"data": [{"embedding": [float("nan")] + [0.1] * 767}]},
        {"data": [{"embedding": [float("inf")] + [0.1] * 767}]},
    ],
)
async def test_embedding_rejects_malformed_or_wrong_dimension_vectors(
    response_body: dict[str, object],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            content=json.dumps(response_body, allow_nan=True).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
        )
        with pytest.raises(ProviderUpstreamError):
            await adapter.create_embedding(
                text="Hello",
                model="text-embedding-3-small",
                dimensions=768,
            )


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, ProviderAuthError),
        (429, ProviderRateLimitError),
        (500, ProviderUpstreamError),
    ],
)
async def test_embedding_maps_http_errors(
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=status_code, json={"error": {"message": "err"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
        )
        with pytest.raises(expected_exc):
            await adapter.create_embedding(
                text="Hello",
                model="text-embedding-3-small",
                dimensions=768,
            )


async def test_embedding_timeout_connection_and_missing_key() -> None:
    async with httpx.AsyncClient() as client:
        no_key_adapter = OpenAIProviderAdapter(http_client=client, api_key=None)
        with pytest.raises(ProviderConfigError):
            await no_key_adapter.create_embedding(
                text="Hello",
                model="text-embedding-3-small",
            )

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
        )
        with pytest.raises(ProviderTimeoutError):
            await adapter.create_embedding(
                text="Hello",
                model="text-embedding-3-small",
            )

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
        )
        with pytest.raises(ProviderUpstreamError):
            await adapter.create_embedding(
                text="Hello",
                model="text-embedding-3-small",
            )


async def test_base_provider_embedding_raises_unsupported() -> None:
    class DummyChatOnlyAdapter(BaseProviderAdapter):
        provider_name = "dummy"

        async def chat_completion(self, payload: dict[str, object]) -> ProviderCompletionResponse:
            return ProviderCompletionResponse(
                provider_name="dummy",
                model_name="dummy-model",
                content="ok",
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                finish_reason="stop",
            )

    adapter = DummyChatOnlyAdapter()
    with pytest.raises(ProviderUnsupportedError):
        await adapter.create_embedding(text="Hello", model="text-embedding-3-small")
