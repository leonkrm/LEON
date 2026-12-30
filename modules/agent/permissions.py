import threading
from typing import Any
from uuid import uuid4

from modules.agent.exceptions import (
    ForbiddenActionError,
    PermissionDeniedError,
    PermissionRequiredError,
    TaskNotFoundError,
)
from modules.agent.models import (
    AccessMode,
    ApprovalStatus,
    PermissionRequest,
    ToolSpec,
    utc_now,
)
from modules.agent.security import assert_not_forbidden_tool, redact_sensitive_args


class PermissionManager:
    """Enforces tool allowlists, read/write separation, and explicit user confirmations."""

    def __init__(
        self,
        *,
        allowed_tools: set[str] | None = None,
    ) -> None:
        self._allowed_tools: set[str] | None = (
            set(allowed_tools) if allowed_tools is not None else None
        )
        self._requests: dict[str, PermissionRequest] = {}
        self._step_index: dict[tuple[str, str], str] = {}
        self._lock = threading.RLock()

    def allow_tool(self, tool_name: str) -> None:
        with self._lock:
            if self._allowed_tools is not None:
                self._allowed_tools.add(tool_name)

    def is_tool_allowed(
        self,
        tool_name: str,
        *,
        agent_allowlist: frozenset[str] | None = None,
    ) -> bool:
        if self._allowed_tools is not None and tool_name not in self._allowed_tools:
            return False
        if agent_allowlist is not None and tool_name not in agent_allowlist:
            return False
        return True

    def check_permission(
        self,
        *,
        task_id: str,
        step_id: str,
        spec: ToolSpec,
        arguments: dict[str, Any],
        agent_allowlist: frozenset[str] | None = None,
    ) -> None:
        assert_not_forbidden_tool(spec.name)

        if not self.is_tool_allowed(spec.name, agent_allowlist=agent_allowlist):
            raise ForbiddenActionError(
                f"Tool '{spec.name}' is not in the active allowlist"
            )

        needs_approval = (
            spec.requires_confirmation or spec.access_mode == AccessMode.WRITE
        )
        if not needs_approval:
            return

        with self._lock:
            key = (task_id, step_id)
            existing_id = self._step_index.get(key)
            if existing_id is not None:
                existing = self._requests[existing_id]
                if existing.status == ApprovalStatus.APPROVED:
                    return
                if existing.status == ApprovalStatus.DENIED:
                    note = f": {existing.decision_note}" if existing.decision_note else ""
                    raise PermissionDeniedError(
                        f"User denied execution of '{spec.name}'{note}"
                    )
                raise PermissionRequiredError(
                    f"Action '{spec.name}' requires explicit user approval",
                    approval_id=existing.approval_id,
                )

            approval_id = str(uuid4())
            request = PermissionRequest(
                approval_id=approval_id,
                task_id=task_id,
                step_id=step_id,
                tool_name=spec.name,
                access_mode=spec.access_mode,
                arguments=redact_sensitive_args(arguments),
                reason=(
                    f"Write or sensitive tool '{spec.name}' requires explicit "
                    "user confirmation before execution."
                ),
            )
            self._requests[approval_id] = request
            self._step_index[key] = approval_id

        raise PermissionRequiredError(
            f"Action '{spec.name}' requires explicit user approval",
            approval_id=approval_id,
        )

    def get_request(self, approval_id: str) -> PermissionRequest:
        with self._lock:
            request = self._requests.get(approval_id)
            if request is None:
                raise TaskNotFoundError(f"Approval request not found: '{approval_id}'")
            return request

    def list_pending(self) -> list[PermissionRequest]:
        with self._lock:
            return [
                req
                for req in self._requests.values()
                if req.status == ApprovalStatus.PENDING
            ]

    def approve(
        self,
        approval_id: str,
        *,
        note: str | None = None,
    ) -> PermissionRequest:
        with self._lock:
            request = self.get_request(approval_id)
            request.status = ApprovalStatus.APPROVED
            request.decided_at = utc_now()
            request.decision_note = note
            return request

    def deny(
        self,
        approval_id: str,
        *,
        reason: str | None = None,
    ) -> PermissionRequest:
        with self._lock:
            request = self.get_request(approval_id)
            request.status = ApprovalStatus.DENIED
            request.decided_at = utc_now()
            request.decision_note = reason
            return request
