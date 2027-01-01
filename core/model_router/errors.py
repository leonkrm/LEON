class ModelRouterError(RuntimeError):
    """Base exception for all Model Router and AI provider failures."""


class ProviderNotFoundError(ModelRouterError):
    """Raised when a requested provider is not registered."""


class ProviderDisabledError(ModelRouterError):
    """Raised when a configured provider is disabled or missing credentials."""


class ModelNotFoundError(ModelRouterError):
    """Raised when a requested model is unavailable on the target provider."""


class ProviderTimeoutError(ModelRouterError):
    """Raised when a provider request exceeds its configured timeout."""


class ProviderConnectionError(ModelRouterError):
    """Raised when the provider endpoint cannot be reached."""


class ProviderAPIError(ModelRouterError):
    """Raised when a provider returns an HTTP error response."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after


class InvalidProviderResponseError(ModelRouterError):
    """Raised when a provider returns malformed, non-text, or empty output."""


class ResourceBudgetError(ModelRouterError):
    """Raised when a model cannot safely fit in available RAM or GPU VRAM."""


class FallbackExhaustedError(ModelRouterError):
    """Raised when primary and all configured fallback routes fail."""

    def __init__(
        self,
        message: str,
        *,
        attempts: tuple[tuple[str, str, str], ...],
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
