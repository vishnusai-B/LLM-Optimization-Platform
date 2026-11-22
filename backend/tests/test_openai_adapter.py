import json

import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.core.config import Settings
from app.main import create_app
from app.providers import (
    OpenAIProviderAdapter,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnsupportedError,
    ProviderUpstreamError,
)


def test_config_allows_missing_key_masks_secret_and_validates_timeout() -> None:
    empty_settings = Settings(openai_api_key="")
    assert empty_settings.openai_api_key is None
    assert empty_settings.openai_base_url == "https://api.openai.com/v1"
    assert empty_settings.openai_timeout_seconds == 30.0

    secret_settings = Settings(openai_api_key="sk-super-secret-value")
    assert "sk-super-secret-value" not in repr(secret_settings)

    with pytest.raises(ValidationError):
        Settings(openai_timeout_seconds=0)


async def test_missing_api_key_raises_config_error() -> None:
    async with httpx.AsyncClient() as client:
        adapter = OpenAIProviderAdapter(http_client=client, api_key=None)
        with pytest.raises(ProviderConfigError):
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )


async def test_authorization_payload_and_response_normalization() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-test",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Paris"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 14,
                    "completion_tokens": 3,
                    "total_tokens": 17,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
            base_url="https://mock.openai.local/v1",
        )
        req_payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Capital of France?"}],
            "temperature": 0.2,
        }
        result = await adapter.chat_completion(req_payload)

    assert captured["url"] == "https://mock.openai.local/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-mock-secret"
    assert captured["payload"] == req_payload

    assert result.provider_name == "openai"
    assert result.model_name == "gpt-4o-mini-2024-07-18"
    assert result.content == "Paris"
    assert result.input_tokens == 14
    assert result.output_tokens == 3
    assert result.total_tokens == 17
    assert result.finish_reason == "stop"


async def test_streaming_request_is_rejected() -> None:
    async with httpx.AsyncClient() as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderUnsupportedError):
            await adapter.chat_completion(
                {
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            )


async def test_invalid_credentials_401_sanitized() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=401,
            json={"error": {"message": "Incorrect API key provided: sk-mock-secret"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderAuthError) as exc_info:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )

    assert "sk-mock-secret" not in str(exc_info.value)
    assert "Incorrect API key" not in str(exc_info.value)


async def test_rate_limit_429() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": {"message": "Too many requests"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderRateLimitError):
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )


async def test_upstream_server_error_sanitized() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=500, text="Internal upstream stack trace secret")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderUpstreamError) as exc_info:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )

    assert "stack trace" not in str(exc_info.value)


async def test_timeout_raises_provider_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated timeout", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client,
            api_key=SecretStr("sk-mock-secret"),
            timeout_seconds=1.0,
        )
        with pytest.raises(ProviderTimeoutError):
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )


async def test_lifespan_manages_shared_http_client() -> None:
    settings = Settings(
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        client = app.state.http_client
        assert isinstance(client, httpx.AsyncClient)
        assert client.is_closed is False
    assert client.is_closed is True


@pytest.mark.parametrize("status_code", [400, 404, 422])
async def test_openai_bad_request_errors_do_not_degrade_health(status_code: int) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            json={"error": {"message": "sensitive-body-token-sk-mock-secret"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderBadRequestError) as exc_info:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert exc_info.value.affects_health is False
    assert "sk-mock-secret" not in str(exc_info.value)
    assert "sensitive-body-token" not in str(exc_info.value)


@pytest.mark.parametrize("status_code", [401, 403])
async def test_openai_auth_error_flags_health_not_retryable(status_code: int) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            json={"error": {"message": "bad key sk-mock-secret"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderAuthError) as exc_info:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )

    assert exc_info.value.retryable is False
    assert exc_info.value.affects_health is True
    assert "sk-mock-secret" not in str(exc_info.value)


async def test_openai_rate_limit_and_5xx_and_connect_error_flags() -> None:
    def rate_limit_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": {"message": "slow down"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(rate_limit_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderRateLimitError) as rl_exc:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert rl_exc.value.retryable is True
    assert rl_exc.value.affects_health is True

    def server_err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=503, text="upstream secret trace")

    async with httpx.AsyncClient(transport=httpx.MockTransport(server_err_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderUpstreamError) as up_exc:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert up_exc.value.retryable is True
    assert up_exc.value.affects_health is True
    assert "upstream secret trace" not in str(up_exc.value)

    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_err_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderUpstreamError) as conn_exc:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert conn_exc.value.retryable is True
    assert conn_exc.value.affects_health is True


async def test_openai_connect_timeout_vs_read_timeout_retryability() -> None:
    def connect_timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_timeout_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderTimeoutError) as ct_exc:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert ct_exc.value.retryable is True
    assert ct_exc.value.affects_health is True

    def read_timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(read_timeout_handler)) as client:
        adapter = OpenAIProviderAdapter(
            http_client=client, api_key=SecretStr("sk-mock-secret")
        )
        with pytest.raises(ProviderTimeoutError) as rt_exc:
            await adapter.chat_completion(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
            )
    assert rt_exc.value.retryable is False
    assert rt_exc.value.affects_health is True
