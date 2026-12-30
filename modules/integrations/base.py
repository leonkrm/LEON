from abc import ABC, abstractmethod
from typing import Any

from modules.integrations.types import (
    IntegrationHealth,
    IntegrationKind,
    IntegrationRequest,
    IntegrationResult,
    IntegrationSettings,
)


class Integration(ABC):
    """Unified base contract for API, external service, local app, and device integrations."""

    kind: IntegrationKind

    def __init__(
        self,
        *,
        display_name: str,
        description: str,
        settings: IntegrationSettings,
    ) -> None:
        self.display_name = display_name.strip()
        self.description = description.strip()
        self.settings = settings

    @property
    def integration_id(self) -> str:
        return self.settings.integration_id

    def validate_settings(self) -> None:
        """Validate integration-specific configuration before execution."""
        return None

    @abstractmethod
    async def health_check(self) -> IntegrationHealth:
        """Return current availability status of this integration."""

    @abstractmethod
    async def execute(self, request: IntegrationRequest) -> IntegrationResult:
        """Execute a validated and permission-checked operation."""

    async def aclose(self) -> None:
        """Release any open transport or device resources."""
        return None

    def describe_public(self) -> dict[str, Any]:
        """Return safe public metadata (never exposes secret values)."""
        perms = self.settings.permissions
        limits = self.settings.limits
        return {
            "integration_id": self.integration_id,
            "kind": self.kind.value,
            "display_name": self.display_name,
            "description": self.description,
            "enabled": self.settings.enabled,
            "endpoint": self.settings.endpoint,
            "uses_secret_env_var": bool(self.settings.secret_env_var),
            "permissions": {
                "allowed_operations": sorted(perms.allowed_operations),
                "allow_read": perms.allow_read,
                "allow_write": perms.allow_write,
                "allow_network": perms.allow_network,
                "allow_local_exec": perms.allow_local_exec,
                "allow_device_access": perms.allow_device_access,
                "require_explicit_approval": perms.require_explicit_approval,
                "allowed_hosts": sorted(perms.allowed_hosts),
            },
            "limits": {
                "timeout_seconds": limits.timeout_seconds,
                "max_response_bytes": limits.max_response_bytes,
                "max_calls_per_minute": limits.max_calls_per_minute,
                "max_concurrent_calls": limits.max_concurrent_calls,
            },
        }
