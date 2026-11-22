from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderCompletionResponse:
    """Normalized non-streaming completion response from an LLM provider."""

    provider_name: str
    model_name: str
    content: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    finish_reason: str | None = None


class ProviderError(Exception):
    """Base exception for safe, sanitized provider errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_code: str,
        retryable: bool = False,
        affects_health: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.retryable = retryable
        self.affects_health = affects_health


class ProviderConfigError(ProviderError):
    def __init__(self, message: str = "Upstream provider is not configured") -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="provider_not_configured",
            retryable=False,
            affects_health=False,
        )


class ProviderBadRequestError(ProviderError):
    def __init__(self, message: str = "Upstream provider rejected the request") -> None:
        super().__init__(
            message,
            status_code=400,
            error_code="provider_bad_request",
            retryable=False,
            affects_health=False,
        )


class ProviderAuthError(ProviderError):
    def __init__(self, message: str = "Upstream provider authentication failed") -> None:
        super().__init__(
            message,
            status_code=502,
            error_code="provider_auth_error",
            retryable=False,
            affects_health=True,
        )


class ProviderRateLimitError(ProviderError):
    def __init__(self, message: str = "Upstream provider rate limit exceeded") -> None:
        super().__init__(
            message,
            status_code=429,
            error_code="provider_rate_limited",
            retryable=True,
            affects_health=True,
        )


class ProviderTimeoutError(ProviderError):
    def __init__(
        self,
        message: str = "Upstream provider request timed out",
        *,
        retryable: bool = True,
        affects_health: bool = True,
    ) -> None:
        super().__init__(
            message,
            status_code=504,
            error_code="provider_timeout",
            retryable=retryable,
            affects_health=affects_health,
        )


class ProviderUpstreamError(ProviderError):
    def __init__(
        self,
        message: str = "Upstream provider error",
        *,
        retryable: bool = True,
        affects_health: bool = True,
    ) -> None:
        super().__init__(
            message,
            status_code=502,
            error_code="provider_upstream_error",
            retryable=retryable,
            affects_health=affects_health,
        )


class ProviderUnsupportedError(ProviderError):
    def __init__(self, message: str = "Operation is not supported") -> None:
        super().__init__(
            message,
            status_code=400,
            error_code="provider_unsupported",
            retryable=False,
            affects_health=False,
        )


class BaseProviderAdapter(ABC):
    """Common interface for all LLM provider adapters."""

    provider_name: str

    @abstractmethod
    async def chat_completion(self, payload: dict[str, Any]) -> ProviderCompletionResponse:
        """Execute a non-streaming chat completion request."""

    async def create_embedding(
        self,
        *,
        text: str,
        model: str,
        dimensions: int | None = None,
    ) -> list[float]:
        """Generate an embedding vector for input text."""
        raise ProviderUnsupportedError("Embeddings are not supported by this provider.")
