class IntegrationError(Exception):
    """Base exception for all LEON Integration subsystem failures."""


class IntegrationNotFoundError(IntegrationError):
    """Raised when an integration ID is not registered."""


class IntegrationConfigError(IntegrationError):
    """Raised when integration settings or required env credentials are invalid."""


class IntegrationPermissionError(IntegrationError):
    """Raised when an operation violates an integration's permission policy."""


class IntegrationUnavailableError(IntegrationError):
    """Raised when an integration is disabled, unreachable, or unhealthy."""


class IntegrationTimeoutError(IntegrationError):
    """Raised when an integration call exceeds its configured timeout."""


class IntegrationResponseError(IntegrationError):
    """Raised when an integration returns malformed, invalid, or unexpected data."""


class IntegrationResourceError(IntegrationError):
    """Raised when rate, concurrency, or payload size limits are exceeded."""
