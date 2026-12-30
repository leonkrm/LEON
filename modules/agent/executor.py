import asyncio
import inspect
import json
import time
from typing import Any

from modules.agent.exceptions import (
    ForbiddenActionError,
    PermissionDeniedError,
    PermissionRequiredError,
    TaskCancelledError,
    ToolArgumentError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolTimeoutError,
    TransientToolError,
)
from modules.agent.history import ExecutionHistory
from modules.agent.models import (
    AccessMode,
    PlanStep,
    StepStatus,
    ToolResult,
    ToolSpec,
)
from modules.agent.permissions import PermissionManager
from modules.agent.registry import ToolRegistry
from modules.agent.security import (
    detect_agent_injection,
    sanitize_tool_output,
)


def _stringify_output(data: Any) -> str:
    if isinstance(data, str):
        return data
    try:
        return json.dumps(data, ensure_ascii=False, default=str)
    except TypeError:
        return str(data)


def _extract_scannable_text(data: Any) -> str:
    """Collect raw unescaped strings from nested tool output for injection scanning."""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        return "\n".join(_extract_scannable_text(v) for v in data.values())
    if isinstance(data, (list, tuple)):
        return "\n".join(_extract_scannable_text(item) for item in data)
    return str(data)


class ToolExecutor:
    """Isolated tool execution engine with validation, timeouts, retries, and audit logging."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        permission_manager: PermissionManager,
        history: ExecutionHistory,
        default_timeout_seconds: float = 15.0,
        max_retries_limit: int = 2,
        retry_delay_seconds: float = 0.05,
    ) -> None:
        self.registry = registry
        self.permission_manager = permission_manager
        self.history = history
        self.default_timeout_seconds = default_timeout_seconds
        self.max_retries_limit = max_retries_limit
        self.retry_delay_seconds = retry_delay_seconds

    async def _invoke_isolated(
        self,
        spec: ToolSpec,
        validated_args: Any,
        *,
        timeout_seconds: float,
        cancel_event: asyncio.Event | None,
    ) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelledError("Task was cancelled before tool execution")

        if inspect.iscoroutinefunction(spec.handler):
            coro = spec.handler(validated_args)
        else:
            coro = asyncio.to_thread(spec.handler, validated_args)

        task = asyncio.create_task(coro)
        cancel_waiter: asyncio.Task[bool] | None = None

        try:
            if cancel_event is None:
                return await asyncio.wait_for(task, timeout=timeout_seconds)

            cancel_waiter = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {task, cancel_waiter},
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not done:
                task.cancel()
                raise ToolTimeoutError(
                    f"Tool '{spec.name}' timed out after {timeout_seconds:.2f}s"
                )

            if cancel_waiter in done and cancel_event.is_set():
                task.cancel()
                raise TaskCancelledError("Task cancelled during tool execution")

            return await task
        except asyncio.TimeoutError as error:
            raise ToolTimeoutError(
                f"Tool '{spec.name}' timed out after {timeout_seconds:.2f}s"
            ) from error
        finally:
            if cancel_waiter is not None and not cancel_waiter.done():
                cancel_waiter.cancel()

    async def execute_step(
        self,
        *,
        task_id: str,
        step: PlanStep,
        agent_allowlist: frozenset[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> ToolResult:
        if cancel_event is not None and cancel_event.is_set():
            step.status = StepStatus.CANCELLED
            raise TaskCancelledError("Task cancelled")

        # 1. Resolve tool and validate arguments strictly before permissions/execution.
        try:
            spec = self.registry.get(step.tool_name)
        except (ToolNotFoundError, ForbiddenActionError) as error:
            step.status = StepStatus.FAILED
            step.error = str(error)
            self.history.record(
                task_id=task_id,
                step_id=step.step_id,
                agent_name=step.agent_name,
                tool_name=step.tool_name,
                access_mode=AccessMode.READ_ONLY,
                arguments=step.arguments,
                attempt=step.attempts + 1,
                status=StepStatus.FAILED,
                duration_ms=0.0,
                error=str(error),
            )
            raise

        try:
            validated_args = self.registry.validate_arguments(
                spec.name,
                step.arguments,
            )
            if spec.pre_check is not None:
                spec.pre_check(validated_args)
        except (ToolArgumentError, ForbiddenActionError) as error:
            step.status = (
                StepStatus.DENIED
                if isinstance(error, ForbiddenActionError)
                else StepStatus.FAILED
            )
            step.error = str(error)
            self.history.record(
                task_id=task_id,
                step_id=step.step_id,
                agent_name=step.agent_name,
                tool_name=spec.name,
                access_mode=spec.access_mode,
                arguments=step.arguments,
                attempt=step.attempts + 1,
                status=step.status,
                duration_ms=0.0,
                error=str(error),
            )
            raise

        # 2. Enforce permissions (allowlist + write confirmation).
        try:
            self.permission_manager.check_permission(
                task_id=task_id,
                step_id=step.step_id,
                spec=spec,
                arguments=step.arguments,
                agent_allowlist=agent_allowlist,
            )
        except PermissionRequiredError as error:
            step.status = StepStatus.AWAITING_APPROVAL
            step.approval_id = error.approval_id
            self.history.record(
                task_id=task_id,
                step_id=step.step_id,
                agent_name=step.agent_name,
                tool_name=spec.name,
                access_mode=spec.access_mode,
                arguments=step.arguments,
                attempt=step.attempts,
                status=StepStatus.AWAITING_APPROVAL,
                duration_ms=0.0,
                error=str(error),
            )
            raise
        except PermissionDeniedError as error:
            step.status = StepStatus.DENIED
            step.error = str(error)
            self.history.record(
                task_id=task_id,
                step_id=step.step_id,
                agent_name=step.agent_name,
                tool_name=spec.name,
                access_mode=spec.access_mode,
                arguments=step.arguments,
                attempt=step.attempts,
                status=StepStatus.DENIED,
                duration_ms=0.0,
                error=str(error),
            )
            raise

        # 3. Execute with bounded retries and timeout isolation.
        configured_retries = (
            step.max_retries if step.max_retries is not None else spec.max_retries
        )
        max_retries = min(max(0, configured_retries), self.max_retries_limit)
        effective_timeout = (
            step.timeout_seconds
            if step.timeout_seconds is not None
            else (spec.timeout_seconds or self.default_timeout_seconds)
        )

        last_error: Exception | None = None
        for attempt_idx in range(1, max_retries + 2):
            if cancel_event is not None and cancel_event.is_set():
                step.status = StepStatus.CANCELLED
                raise TaskCancelledError("Task cancelled")

            step.status = StepStatus.RUNNING
            step.attempts += 1
            started = time.perf_counter()

            try:
                raw_output = await self._invoke_isolated(
                    spec,
                    validated_args,
                    timeout_seconds=effective_timeout,
                    cancel_event=cancel_event,
                )
                duration_ms = (time.perf_counter() - started) * 1000.0
                raw_text = _stringify_output(raw_output)
                scannable_text = _extract_scannable_text(raw_output)
                injection_flags = detect_agent_injection(scannable_text)
                sanitized_text = sanitize_tool_output(raw_text)

                result = ToolResult(
                    tool_name=spec.name,
                    success=True,
                    data=raw_output,
                    output_text=sanitized_text,
                    duration_ms=round(duration_ms, 2),
                    injection_flags=injection_flags,
                )
                step.status = StepStatus.COMPLETED
                step.result = result
                step.error = None
                self.history.record(
                    task_id=task_id,
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    tool_name=spec.name,
                    access_mode=spec.access_mode,
                    arguments=step.arguments,
                    attempt=step.attempts,
                    status=StepStatus.COMPLETED,
                    duration_ms=duration_ms,
                    output_preview=sanitized_text,
                    injection_flags=injection_flags,
                )
                return result

            except TaskCancelledError:
                duration_ms = (time.perf_counter() - started) * 1000.0
                step.status = StepStatus.CANCELLED
                step.error = "Task cancelled"
                self.history.record(
                    task_id=task_id,
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    tool_name=spec.name,
                    access_mode=spec.access_mode,
                    arguments=step.arguments,
                    attempt=step.attempts,
                    status=StepStatus.CANCELLED,
                    duration_ms=duration_ms,
                    error="Task cancelled",
                )
                raise

            except (ForbiddenActionError, PermissionDeniedError, ToolArgumentError) as error:
                duration_ms = (time.perf_counter() - started) * 1000.0
                step.status = (
                    StepStatus.DENIED
                    if isinstance(error, PermissionDeniedError)
                    else StepStatus.FAILED
                )
                step.error = str(error)
                self.history.record(
                    task_id=task_id,
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    tool_name=spec.name,
                    access_mode=spec.access_mode,
                    arguments=step.arguments,
                    attempt=step.attempts,
                    status=step.status,
                    duration_ms=duration_ms,
                    error=str(error),
                )
                raise

            except TransientToolError as error:
                duration_ms = (time.perf_counter() - started) * 1000.0
                last_error = error
                self.history.record(
                    task_id=task_id,
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    tool_name=spec.name,
                    access_mode=spec.access_mode,
                    arguments=step.arguments,
                    attempt=step.attempts,
                    status=StepStatus.FAILED,
                    duration_ms=duration_ms,
                    error=str(error),
                )
                if attempt_idx <= max_retries:
                    await asyncio.sleep(self.retry_delay_seconds)
                    continue
                step.status = StepStatus.FAILED
                step.error = str(error)
                raise

            except Exception as error:
                duration_ms = (time.perf_counter() - started) * 1000.0
                wrapped = (
                    error
                    if isinstance(error, ToolExecutionError)
                    else ToolExecutionError(
                        f"Tool '{spec.name}' failed: {type(error).__name__}: {error}"
                    )
                )
                step.status = StepStatus.FAILED
                step.error = str(wrapped)
                self.history.record(
                    task_id=task_id,
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    tool_name=spec.name,
                    access_mode=spec.access_mode,
                    arguments=step.arguments,
                    attempt=step.attempts,
                    status=StepStatus.FAILED,
                    duration_ms=duration_ms,
                    error=str(wrapped),
                )
                raise wrapped from error

        assert last_error is not None
        raise last_error
