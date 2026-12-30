from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IntegrationKind(str, Enum):
    API = "api"
    EXTERNAL_SERVICE = "external_service"
    LOCAL_APP = "local_app"
    DEVICE = "device"


class IntegrationStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    DISABLED = "disabled"
    DENIED = "denied"


@dataclass(frozen=True)
class IntegrationPermissions:
    """Explicit least-privilege permission scope for an individual integration."""

    allowed_operations: frozenset[str] = field(default_factory=frozenset)
    allow_read: bool = True
    allow_write: bool = False
    allow_network: bool = False
    allow_local_exec: bool = False
    allow_device_access: bool = False
    require_explicit_approval: bool = False
    allowed_hosts: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class IntegrationResourceLimits:
    """Per-integration timeout, payload, rate, and concurrency ceilings."""

    timeout_seconds: float = 15.0
    max_response_bytes: int = 1_048_576  # 1 MB
    max_calls_per_minute: int = 60
    max_concurrent_calls: int = 4

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_response_bytes < 256:
            raise ValueError("max_response_bytes must be at least 256")
        if self.max_calls_per_minute < 1:
            raise ValueError("max_calls_per_minute must be at least 1")
        if self.max_concurrent_calls < 1:
            raise ValueError("max_concurrent_calls must be at least 1")


@dataclass(frozen=True)
class IntegrationSettings:
    """Configuration for a single integration; secrets referenced only via env var."""

    integration_id: str
    enabled: bool = False
    endpoint: str | None = None
    secret_env_var: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    permissions: IntegrationPermissions = field(
        default_factory=IntegrationPermissions
    )
    limits: IntegrationResourceLimits = field(
        default_factory=IntegrationResourceLimits
    )

    def __post_init__(self) -> None:
        if not self.integration_id.strip():
            raise ValueError("integration_id cannot be empty")


@dataclass(frozen=True)
class IntegrationRequest:
    operation: str
    payload: dict[str, Any] = field(default_factory=dict)
    is_write: bool = False
    approved: bool = False

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("operation cannot be empty")


@dataclass(frozen=True)
class IntegrationHealth:
    integration_id: str
    kind: IntegrationKind
    status: IntegrationStatus
    message: str = ""
    latency_ms: float | None = None


@dataclass(frozen=True)
class IntegrationResult:
    integration_id: str
    kind: IntegrationKind
    operation: str
    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    status_code: int | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
