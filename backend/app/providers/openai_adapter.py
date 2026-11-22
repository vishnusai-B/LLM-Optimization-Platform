import logging
import math
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.config import SEMANTIC_CACHE_EMBEDDING_DIM
from app.providers.base import (
    BaseProviderAdapter,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderCompletionResponse,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnsupportedError,
    ProviderUpstreamError,
)

logger = logging.getLogger(__name__)


def _safe_nonneg_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str):
        try:
            return max(0, int(value))
        except ValueError:
            return 0
    return 0


class OpenAIProviderAdapter(BaseProviderAdapter):
    """Non-streaming OpenAI Chat Completions adapter using a shared httpx.AsyncClient."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        api_key: SecretStr | None,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._client = http_client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def _post_json(
        self,
        *,
        path: str,
        payload: dict[str, Any],
        model_label: str,
    ) -> dict[str, Any]:
        raw_key = self._api_key.get_secret_value().strip() if self._api_key else ""
        if not raw_key:
            raise ProviderConfigError("OpenAI API key is not configured.")

        url = f"{self._base_url}{path}"
        headers = {
            "Authorization": f"Bearer {raw_key}",
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            is_read_timeout = isinstance(exc, httpx.ReadTimeout)
            logger.warning(
                "Provider timeout: provider=%s model=%s err=%s",
                self.provider_name,
                model_label,
                type(exc).__name__,
            )
            raise ProviderTimeoutError(
                "OpenAI request timed out.",
                retryable=not is_read_timeout,
                affects_health=True,
            ) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "Provider request error: provider=%s model=%s err=%s",
                self.provider_name,
                model_label,
                type(exc).__name__,
            )
            raise ProviderUpstreamError(
                "Failed to reach OpenAI upstream.",
                retryable=True,
                affects_health=True,
            ) from exc

        if response.status_code in (401, 403):
            logger.warning(
                "Provider auth failure: provider=%s model=%s status=%d",
                self.provider_name,
                model_label,
                response.status_code,
            )
            raise ProviderAuthError("OpenAI authentication failed.")

        if response.status_code == 429:
            logger.warning(
                "Provider rate limited: provider=%s model=%s status=429",
                self.provider_name,
                model_label,
            )
            raise ProviderRateLimitError("OpenAI rate limit exceeded.")

        if response.status_code >= 500:
            logger.warning(
                "Provider upstream error: provider=%s model=%s status=%d",
                self.provider_name,
                model_label,
                response.status_code,
            )
            raise ProviderUpstreamError(
                f"OpenAI returned upstream error status {response.status_code}.",
                retryable=True,
                affects_health=True,
            )

        if response.status_code >= 400:
            logger.warning(
                "Provider bad request: provider=%s model=%s status=%d",
                self.provider_name,
                model_label,
                response.status_code,
            )
            raise ProviderBadRequestError(
                f"OpenAI rejected the request with status {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderUpstreamError("OpenAI returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise ProviderUpstreamError("OpenAI returned unexpected response format.")

        return data

    async def chat_completion(self, payload: dict[str, Any]) -> ProviderCompletionResponse:
        if payload.get("stream") is True:
            raise ProviderUnsupportedError(
                "Streaming chat completions are not supported yet."
            )

        requested_model = str(payload.get("model", ""))
        data = await self._post_json(
            path="/chat/completions",
            payload=payload,
            model_label=requested_model,
        )

        choices = data.get("choices") or []
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = first_choice.get("message") or {}
        content = message.get("content") if isinstance(message.get("content"), str) else ""
        finish_reason = (
            first_choice.get("finish_reason")
            if isinstance(first_choice.get("finish_reason"), str)
            else None
        )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        input_tokens = _safe_nonneg_int(usage.get("prompt_tokens"))
        output_tokens = _safe_nonneg_int(usage.get("completion_tokens"))
        raw_total = usage.get("total_tokens")
        total_tokens = (
            _safe_nonneg_int(raw_total)
            if raw_total is not None
            else (input_tokens + output_tokens)
        )
        model_name = str(data.get("model") or requested_model)

        logger.info(
            "Provider completion succeeded: provider=%s model=%s tokens=%d",
            self.provider_name,
            model_name,
            total_tokens,
        )

        return ProviderCompletionResponse(
            provider_name=self.provider_name,
            model_name=model_name,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
        )

    async def create_embedding(
        self,
        *,
        text: str,
        model: str,
        dimensions: int | None = None,
    ) -> list[float]:
        """Generate and strictly validate an embedding vector matching the schema dimension."""
        if not text or not text.strip():
            raise ProviderUnsupportedError("Embedding input text must not be blank.")

        expected_dim = (
            dimensions if dimensions is not None else SEMANTIC_CACHE_EMBEDDING_DIM
        )
        if expected_dim != SEMANTIC_CACHE_EMBEDDING_DIM:
            raise ProviderUnsupportedError(
                f"Only {SEMANTIC_CACHE_EMBEDDING_DIM}-dimensional embeddings are supported by the current schema."
            )

        data = await self._post_json(
            path="/embeddings",
            payload={
                "input": text,
                "model": model,
                "dimensions": expected_dim,
            },
            model_label=model,
        )

        items = data.get("data")
        if not isinstance(items, list) or not items or not isinstance(items[0], dict):
            raise ProviderUpstreamError("OpenAI returned missing embedding data.")

        raw_vector = items[0].get("embedding")
        if not isinstance(raw_vector, list) or len(raw_vector) != expected_dim:
            raise ProviderUpstreamError("OpenAI returned invalid embedding dimensions.")

        vector: list[float] = []
        for value in raw_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProviderUpstreamError("OpenAI returned non-numeric embedding values.")
            float_val = float(value)
            if not math.isfinite(float_val):
                raise ProviderUpstreamError("OpenAI returned non-finite embedding values.")
            vector.append(float_val)

        logger.info(
            "Provider embedding succeeded: provider=%s model=%s dimensions=%d",
            self.provider_name,
            model,
            len(vector),
        )
        return vector
