from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AccessMode(StrEnum):
    READ_ONLY = "read_only"
    WRITE = "write"
    SYSTEM_DIAGNOSTIC = "system_diagnostic"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"
    CANCELLED = "cancelled"


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


ToolHandler = Callable[[BaseModel], Any | Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    access_mode: AccessMode
    args_schema: type[BaseModel]
    handler: ToolHandler
    timeout_seconds: float = 15.0
    requires_confirmation: bool = False
    max_retries: int = 0
    pre_check: Callable[[BaseModel], None] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tool name cannot be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    success: bool
    data: Any
    output_text: str
    duration_ms: float
    warnings: tuple[str, ...] = ()
    injection_flags: tuple[str, ...] = ()


@dataclass
class PlanStep:
    step_id: str
    description: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    agent_name: str = "general"
    max_retries: int | None = None
    timeout_seconds: float | None = None
    fallback_tool: str | None = None
    fallback_arguments: dict[str, Any] | None = None
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    result: ToolResult | None = None
    error: str | None = None
    approval_id: str | None = None


@dataclass
class TaskPlan:
    goal: str
    agent_name: str
    steps: list[PlanStep] = field(default_factory=list)


@dataclass
class PermissionRequest:
    approval_id: str
    task_id: str
    step_id: str
    tool_name: str
    access_mode: AccessMode
    arguments: dict[str, Any]
    reason: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime = field(default_factory=utc_now)
    decided_at: datetime | None = None
    decision_note: str | None = None


@dataclass(frozen=True)
class ExecutionRecord:
    record_id: str
    task_id: str
    step_id: str
    agent_name: str
    tool_name: str
    access_mode: AccessMode
    arguments: dict[str, Any]
    attempt: int
    status: StepStatus
    duration_ms: float
    output_preview: str | None = None
    error: str | None = None
    injection_flags: tuple[str, ...] = ()
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class TaskState:
    task_id: str
    goal: str
    agent_name: str
    plan: TaskPlan
    status: TaskStatus = TaskStatus.PENDING
    current_step_index: int = 0
    pending_approval_id: str | None = None
    final_output: str | None = None
    error: str | None = None
    injection_warnings: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
