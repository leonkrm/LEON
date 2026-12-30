from collections.abc import Awaitable, Callable
import inspect
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from modules.integrations.base import Integration
from modules.integrations.exceptions import (
    IntegrationConfigError,
    IntegrationError,
    IntegrationPermissionError,
    IntegrationResourceError,
    IntegrationResponseError,
    IntegrationTimeoutError,
    IntegrationUnavailableError,
)
from modules.integrations.types import (
    IntegrationHealth,
    IntegrationKind,
    IntegrationRequest,
    IntegrationResult,
    IntegrationSettings,
    IntegrationStatus,
)


def _validate_http_endpoint(
    endpoint: str | None,
    allowed_hosts: frozenset[str],
) -> str:
    if not endpoint or not endpoint.strip():
        raise IntegrationConfigError("HTTP integration requires a non-empty endpoint URL")
    parsed = urlparse(endpoint.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise IntegrationConfigError(
            f"Invalid HTTP endpoint URL: '{endpoint}'"
        )
    if allowed_hosts and parsed.hostname.lower() not in {
        h.lower() for h in allowed_hosts
    }:
        raise IntegrationPermissionError(
            f"Host '{parsed.hostname}' is not in integration allowed_hosts"
        )
    return endpoint.strip().rstrip("/")


class HTTPAPIIntegration(Integration):
    """Unified adapter for HTTP/REST API integrations."""

    kind = IntegrationKind.API

    def __init__(
        self,
        *,
        display_name: str,
        description: str,
        settings: IntegrationSettings,
        health_path: str = "/health",
        required_response_keys: tuple[str, ...] = (),
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            display_name=display_name,
            description=description,
            settings=settings,
        )
        self.health_path = health_path
        self.required_response_keys = required_response_keys
        self._client = client
        self._owns_client = client is None

    def validate_settings(self) -> None:
        _validate_http_endpoint(
            self.settings.endpoint,
            self.settings.permissions.allowed_hosts,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            base_url = _validate_http_endpoint(
                self.settings.endpoint,
                self.settings.permissions.allowed_hosts,
            )
            self._client = httpx.AsyncClient(
                base_url=base_url,
                timeout=self.settings.limits.timeout_seconds,
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if (
            self._owns_client
            and self._client is not None
            and not self._client.is_closed
        ):
            await self._client.aclose()
            self._client = None

    def _build_headers(self) -> dict[str, str]:
        return {"Accept": "application/json"}

    async def health_check(self) -> IntegrationHealth:
        if not self.settings.enabled:
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.DISABLED,
                message="Integration is disabled",
            )
        try:
            self.validate_settings()
        except IntegrationError as error:
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.UNAVAILABLE,
                message=str(error),
            )

        started = time.perf_counter()
        try:
            resp = await self._get_client().get(
                self.health_path,
                headers=self._build_headers(),
                timeout=min(5.0, self.settings.limits.timeout_seconds),
            )
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            if 200 <= resp.status_code < 400:
                return IntegrationHealth(
                    integration_id=self.integration_id,
                    kind=self.kind,
                    status=IntegrationStatus.HEALTHY,
                    message=f"HTTP {resp.status_code}",
                    latency_ms=elapsed,
                )
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.DEGRADED,
                message=f"Health check returned HTTP {resp.status_code}",
                latency_ms=elapsed,
            )
        except httpx.HTTPError as error:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.UNAVAILABLE,
                message=str(error),
                latency_ms=elapsed,
            )

    async def execute(self, request: IntegrationRequest) -> IntegrationResult:
        self.validate_settings()
        method = str(request.payload.get("method", "GET")).upper()
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise IntegrationConfigError(f"Unsupported HTTP method '{method}'")
        if method in {"POST", "PUT", "PATCH", "DELETE"} and not (
            request.is_write and self.settings.permissions.allow_write
        ):
            raise IntegrationPermissionError(
                f"HTTP method '{method}' requires write permission on '{self.integration_id}'"
            )

        path = str(request.payload.get("path", "/")).strip() or "/"
        if not path.startswith("/"):
            path = "/" + path
        params = request.payload.get("params")
        body = request.payload.get("json")

        started = time.perf_counter()
        try:
            response = await self._get_client().request(
                method,
                path,
                params=params if isinstance(params, dict) else None,
                json=body if body is not None else None,
                headers=self._build_headers(),
                timeout=self.settings.limits.timeout_seconds,
            )
        except httpx.TimeoutException as error:
            raise IntegrationTimeoutError(
                f"Integration '{self.integration_id}' timed out after "
                f"{self.settings.limits.timeout_seconds}s"
            ) from error
        except httpx.ConnectError as error:
            raise IntegrationUnavailableError(
                f"Integration '{self.integration_id}' is unreachable: {error}"
            ) from error
        except httpx.HTTPError as error:
            raise IntegrationUnavailableError(
                f"Integration '{self.integration_id}' transport error: {error}"
            ) from error

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)

        raw_content = response.content
        if len(raw_content) > self.settings.limits.max_response_bytes:
            raise IntegrationResourceError(
                f"Integration '{self.integration_id}' response size "
                f"({len(raw_content)} bytes) exceeded limit "
                f"({self.settings.limits.max_response_bytes} bytes)"
            )

        if response.status_code >= 500:
            raise IntegrationUnavailableError(
                f"Integration '{self.integration_id}' returned server error HTTP {response.status_code}"
            )
        if response.status_code >= 400:
            raise IntegrationResponseError(
                f"Integration '{self.integration_id}' rejected request with HTTP {response.status_code}"
            )

        try:
            parsed = response.json()
        except ValueError as error:
            raise IntegrationResponseError(
                f"Integration '{self.integration_id}' returned invalid JSON"
            ) from error

        if not isinstance(parsed, dict):
            raise IntegrationResponseError(
                f"Integration '{self.integration_id}' response must be a JSON object"
            )

        missing = [
            key for key in self.required_response_keys if key not in parsed
        ]
        if missing:
            raise IntegrationResponseError(
                f"Integration '{self.integration_id}' response missing required keys: {missing}"
            )

        return IntegrationResult(
            integration_id=self.integration_id,
            kind=self.kind,
            operation=request.operation,
            success=True,
            data=parsed,
            status_code=response.status_code,
            latency_ms=elapsed,
        )


class ExternalServiceIntegration(HTTPAPIIntegration):
    """Adapter for external cloud/SaaS services using env-backed credentials."""

    kind = IntegrationKind.EXTERNAL_SERVICE

    def _resolve_secret(self) -> str:
        env_var = self.settings.secret_env_var
        if not env_var:
            return ""
        secret = os.getenv(env_var, "").strip()
        if not secret:
            raise IntegrationConfigError(
                f"External service '{self.integration_id}' requires environment "
                f"variable '{env_var}' to be configured"
            )
        return secret

    def validate_settings(self) -> None:
        super().validate_settings()
        if self.settings.secret_env_var:
            self._resolve_secret()

    def _build_headers(self) -> dict[str, str]:
        headers = super()._build_headers()
        if self.settings.secret_env_var:
            token = self._resolve_secret()
            headers["Authorization"] = f"Bearer {token}"
        return headers


LocalActionHandler = Callable[
    [dict[str, Any]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


class LocalAppIntegration(Integration):
    """Adapter for local Fedora/desktop applications with explicit action allowlisting."""

    kind = IntegrationKind.LOCAL_APP

    def __init__(
        self,
        *,
        display_name: str,
        description: str,
        settings: IntegrationSettings,
        actions: dict[str, LocalActionHandler],
        availability_probe: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(
            display_name=display_name,
            description=description,
            settings=settings,
        )
        self._actions = dict(actions)
        self._availability_probe = availability_probe

    async def health_check(self) -> IntegrationHealth:
        if not self.settings.enabled:
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.DISABLED,
                message="Local app integration is disabled",
            )
        available = (
            self._availability_probe()
            if self._availability_probe is not None
            else True
        )
        return IntegrationHealth(
            integration_id=self.integration_id,
            kind=self.kind,
            status=(
                IntegrationStatus.HEALTHY
                if available
                else IntegrationStatus.UNAVAILABLE
            ),
            message="Available" if available else "Local application not available",
        )

    async def execute(self, request: IntegrationRequest) -> IntegrationResult:
        if self._availability_probe is not None and not self._availability_probe():
            raise IntegrationUnavailableError(
                f"Local application '{self.integration_id}' is unavailable"
            )
        handler = self._actions.get(request.operation)
        if handler is None:
            raise IntegrationPermissionError(
                f"Operation '{request.operation}' is not registered on local app "
                f"'{self.integration_id}'"
            )

        started = time.perf_counter()
        try:
            outcome = handler(request.payload)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except IntegrationError:
            raise
        except Exception as error:
            raise IntegrationResponseError(
                f"Local app '{self.integration_id}' action '{request.operation}' failed: {error}"
            ) from error

        if not isinstance(outcome, dict):
            raise IntegrationResponseError(
                f"Local app '{self.integration_id}' action returned non-dict result"
            )

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        return IntegrationResult(
            integration_id=self.integration_id,
            kind=self.kind,
            operation=request.operation,
            success=True,
            data=outcome,
            latency_ms=elapsed,
        )


DeviceActionHandler = Callable[
    [str, dict[str, Any]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


class DeviceIntegration(Integration):
    """Permission-gated adapter for local/network hardware devices (default-deny)."""

    kind = IntegrationKind.DEVICE

    def __init__(
        self,
        *,
        display_name: str,
        description: str,
        settings: IntegrationSettings,
        device_handler: DeviceActionHandler | None = None,
        availability_probe: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(
            display_name=display_name,
            description=description,
            settings=settings,
        )
        self._device_handler = device_handler
        self._availability_probe = availability_probe

    async def health_check(self) -> IntegrationHealth:
        if not self.settings.enabled:
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.DISABLED,
                message="Device integration is disabled",
            )
        if not self.settings.permissions.allow_device_access:
            return IntegrationHealth(
                integration_id=self.integration_id,
                kind=self.kind,
                status=IntegrationStatus.DENIED,
                message="Device access denied by permission policy",
            )
        available = (
            self._availability_probe()
            if self._availability_probe is not None
            else (self._device_handler is not None)
        )
        return IntegrationHealth(
            integration_id=self.integration_id,
            kind=self.kind,
            status=(
                IntegrationStatus.HEALTHY
                if available
                else IntegrationStatus.UNAVAILABLE
            ),
            message="Device ready" if available else "Device not connected",
        )

    async def execute(self, request: IntegrationRequest) -> IntegrationResult:
        if not self.settings.permissions.allow_device_access:
            raise IntegrationPermissionError(
                f"Device '{self.integration_id}' access denied: allow_device_access is False"
            )
        if (
            self.settings.permissions.require_explicit_approval
            and not request.approved
        ):
            raise IntegrationPermissionError(
                f"Device '{self.integration_id}' requires explicit user approval"
            )
        if self._availability_probe is not None and not self._availability_probe():
            raise IntegrationUnavailableError(
                f"Device '{self.integration_id}' is unavailable or disconnected"
            )
        if self._device_handler is None:
            raise IntegrationUnavailableError(
                f"Device '{self.integration_id}' has no driver attached"
            )

        started = time.perf_counter()
        try:
            outcome = self._device_handler(request.operation, request.payload)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except IntegrationError:
            raise
        except Exception as error:
            raise IntegrationResponseError(
                f"Device '{self.integration_id}' failed during '{request.operation}': {error}"
            ) from error

        if not isinstance(outcome, dict):
            raise IntegrationResponseError(
                f"Device '{self.integration_id}' returned malformed response"
            )

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        return IntegrationResult(
            integration_id=self.integration_id,
            kind=self.kind,
            operation=request.operation,
            success=True,
            data=outcome,
            latency_ms=elapsed,
        )
