import asyncio
from collections import deque
from collections.abc import Callable
import platform
import time

from modules.integrations.adapters import (
    DeviceIntegration,
    ExternalServiceIntegration,
    HTTPAPIIntegration,
    LocalAppIntegration,
)
from modules.integrations.base import Integration
from modules.integrations.exceptions import (
    IntegrationNotFoundError,
    IntegrationPermissionError,
    IntegrationResourceError,
    IntegrationTimeoutError,
    IntegrationUnavailableError,
)
from modules.integrations.types import (
    IntegrationHealth,
    IntegrationKind,
    IntegrationPermissions,
    IntegrationRequest,
    IntegrationResourceLimits,
    IntegrationResult,
    IntegrationSettings,
)


class IntegrationManager:
    """Central registry, permission enforcer, and resource guard for LEON integrations."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._integrations: dict[str, Integration] = {}
        self._call_timestamps: dict[str, deque[float]] = {}
        self._in_flight: dict[str, int] = {}
        self._clock = clock or time.monotonic

    def register(self, integration: Integration) -> None:
        integration_id = integration.integration_id
        self._integrations[integration_id] = integration
        self._call_timestamps.setdefault(integration_id, deque())
        self._in_flight.setdefault(integration_id, 0)

    def unregister(self, integration_id: str) -> bool:
        removed = self._integrations.pop(integration_id, None)
        self._call_timestamps.pop(integration_id, None)
        self._in_flight.pop(integration_id, None)
        return removed is not None

    def get(self, integration_id: str) -> Integration:
        integration = self._integrations.get(integration_id)
        if integration is None:
            raise IntegrationNotFoundError(
                f"Integration '{integration_id}' is not registered"
            )
        return integration

    def list_integrations(self) -> list[dict[str, object]]:
        return [
            item.describe_public() for item in self._integrations.values()
        ]

    def _enforce_permissions(
        self,
        integration: Integration,
        request: IntegrationRequest,
    ) -> None:
        perms = integration.settings.permissions
        if request.operation not in perms.allowed_operations:
            raise IntegrationPermissionError(
                f"Operation '{request.operation}' is not permitted for "
                f"integration '{integration.integration_id}'"
            )
        if request.is_write and not perms.allow_write:
            raise IntegrationPermissionError(
                f"Write operations are denied for integration '{integration.integration_id}'"
            )
        if not request.is_write and not perms.allow_read:
            raise IntegrationPermissionError(
                f"Read operations are denied for integration '{integration.integration_id}'"
            )
        if (
            integration.kind
            in {IntegrationKind.API, IntegrationKind.EXTERNAL_SERVICE}
            and not perms.allow_network
        ):
            raise IntegrationPermissionError(
                f"Network access is disabled for integration '{integration.integration_id}'"
            )
        if (
            integration.kind == IntegrationKind.LOCAL_APP
            and not perms.allow_local_exec
        ):
            raise IntegrationPermissionError(
                f"Local app execution is disabled for integration '{integration.integration_id}'"
            )
        if (
            integration.kind == IntegrationKind.DEVICE
            and not perms.allow_device_access
        ):
            raise IntegrationPermissionError(
                f"Device access is disabled for integration '{integration.integration_id}'"
            )
        if perms.require_explicit_approval and not request.approved:
            raise IntegrationPermissionError(
                f"Integration '{integration.integration_id}' requires explicit approval"
            )

    def _check_and_reserve_quota(self, integration: Integration) -> None:
        iid = integration.integration_id
        limits = integration.settings.limits

        active = self._in_flight.get(iid, 0)
        if active >= limits.max_concurrent_calls:
            raise IntegrationResourceError(
                f"Integration '{iid}' concurrency limit ({limits.max_concurrent_calls}) exceeded"
            )

        now = self._clock()
        window = self._call_timestamps.setdefault(iid, deque())
        cutoff = now - 60.0
        while window and window[0] < cutoff:
            window.popleft()

        if len(window) >= limits.max_calls_per_minute:
            raise IntegrationResourceError(
                f"Integration '{iid}' rate limit ({limits.max_calls_per_minute}/min) exceeded"
            )

        window.append(now)
        self._in_flight[iid] = active + 1

    async def execute(
        self,
        integration_id: str,
        request: IntegrationRequest,
    ) -> IntegrationResult:
        integration = self.get(integration_id)

        if not integration.settings.enabled:
            raise IntegrationUnavailableError(
                f"Integration '{integration_id}' is disabled"
            )

        self._enforce_permissions(integration, request)
        integration.validate_settings()
        self._check_and_reserve_quota(integration)

        try:
            return await asyncio.wait_for(
                integration.execute(request),
                timeout=integration.settings.limits.timeout_seconds,
            )
        except asyncio.TimeoutError as error:
            raise IntegrationTimeoutError(
                f"Integration '{integration_id}' exceeded timeout of "
                f"{integration.settings.limits.timeout_seconds}s"
            ) from error
        finally:
            self._in_flight[integration_id] = max(
                0,
                self._in_flight.get(integration_id, 1) - 1,
            )

    async def health_check_all(self) -> list[IntegrationHealth]:
        results: list[IntegrationHealth] = []
        for integration in self._integrations.values():
            results.append(await integration.health_check())
        return results

    async def aclose(self) -> None:
        for integration in self._integrations.values():
            await integration.aclose()


def build_default_integration_manager() -> IntegrationManager:
    """Create LEON's default IntegrationManager with safe, least-privilege adapters.

    All network, external service, and camera/device integrations start disabled
    or denied until explicitly enabled and authorized by the user.
    """
    manager = IntegrationManager()

    # 1. Local Application integration (read-only host info enabled safely)
    manager.register(
        LocalAppIntegration(
            display_name="Fedora Desktop Environment",
            description="Safe read-only local host metadata for LEON.",
            settings=IntegrationSettings(
                integration_id="local_desktop",
                enabled=True,
                permissions=IntegrationPermissions(
                    allowed_operations=frozenset({"system_info"}),
                    allow_read=True,
                    allow_write=False,
                    allow_local_exec=True,
                ),
                limits=IntegrationResourceLimits(
                    timeout_seconds=5.0,
                    max_calls_per_minute=60,
                ),
            ),
            actions={
                "system_info": lambda _payload: {
                    "os": platform.system(),
                    "release": platform.release(),
                    "python": platform.python_version(),
                }
            },
        )
    )

    # 2. HTTP API template (disabled by default until user configures endpoint)
    manager.register(
        HTTPAPIIntegration(
            display_name="Custom Webhook / REST API",
            description="Configurable HTTP API integration (disabled by default).",
            settings=IntegrationSettings(
                integration_id="custom_http_api",
                enabled=False,
                endpoint="http://127.0.0.1:8080",
                permissions=IntegrationPermissions(
                    allowed_operations=frozenset({"query"}),
                    allow_read=True,
                    allow_write=False,
                    allow_network=False,
                    allowed_hosts=frozenset({"127.0.0.1", "localhost"}),
                ),
            ),
        )
    )

    # 3. External Service template (disabled by default; secret via env var only)
    manager.register(
        ExternalServiceIntegration(
            display_name="External Cloud Service",
            description="Template external service integration with env-backed auth (disabled).",
            settings=IntegrationSettings(
                integration_id="external_service_template",
                enabled=False,
                endpoint="https://api.example.invalid",
                secret_env_var="LEON_EXTERNAL_SERVICE_API_KEY",
                permissions=IntegrationPermissions(
                    allowed_operations=frozenset({"status"}),
                    allow_read=True,
                    allow_write=False,
                    allow_network=False,
                ),
            ),
        )
    )

    # 4. Device / Camera slot (strict default-deny — NEVER connects without permission)
    manager.register(
        DeviceIntegration(
            display_name="Local Camera & Devices",
            description="Permission-gated device integration (disabled and denied by default).",
            settings=IntegrationSettings(
                integration_id="local_camera_device",
                enabled=False,
                permissions=IntegrationPermissions(
                    allowed_operations=frozenset({"capture_frame", "device_info"}),
                    allow_read=True,
                    allow_write=False,
                    allow_device_access=False,
                    require_explicit_approval=True,
                ),
            ),
        )
    )

    return manager
