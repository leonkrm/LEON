import logging
import threading
from typing import Any
from uuid import uuid4

from modules.agent.models import AccessMode, ExecutionRecord, StepStatus
from modules.agent.security import redact_sensitive_args


logger = logging.getLogger(__name__)


class ExecutionHistory:
    """Thread-safe audit log of all agent tool execution attempts."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max_records
        self._records: list[ExecutionRecord] = []
        self._lock = threading.RLock()

    def record(
        self,
        *,
        task_id: str,
        step_id: str,
        agent_name: str,
        tool_name: str,
        access_mode: AccessMode,
        arguments: dict[str, Any],
        attempt: int,
        status: StepStatus,
        duration_ms: float,
        output_preview: str | None = None,
        error: str | None = None,
        injection_flags: tuple[str, ...] = (),
    ) -> ExecutionRecord:
        preview = output_preview
        if preview is not None and len(preview) > 400:
            preview = preview[:397] + "..."

        entry = ExecutionRecord(
            record_id=str(uuid4()),
            task_id=task_id,
            step_id=step_id,
            agent_name=agent_name,
            tool_name=tool_name,
            access_mode=access_mode,
            arguments=redact_sensitive_args(arguments),
            attempt=attempt,
            status=status,
            duration_ms=round(duration_ms, 2),
            output_preview=preview,
            error=error,
            injection_flags=injection_flags,
        )

        with self._lock:
            self._records.append(entry)
            if len(self._records) > self.max_records:
                self._records = self._records[-self.max_records :]

        logger.info(
            "agent_exec task=%s step=%s tool=%s attempt=%d status=%s duration_ms=%.1f",
            task_id,
            step_id,
            tool_name,
            attempt,
            status.value,
            entry.duration_ms,
        )
        return entry

    def for_task(self, task_id: str) -> list[ExecutionRecord]:
        with self._lock:
            return [item for item in self._records if item.task_id == task_id]

    def recent(self, *, limit: int = 50) -> list[ExecutionRecord]:
        with self._lock:
            return list(self._records[-limit:])
