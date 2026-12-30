from pathlib import Path
from typing import Any

from modules.agent.agents import AgentProfile, TaskPlanner
from modules.agent.exceptions import (
    AgentDisabledError,
    AgentError,
    PermissionDeniedError,
    PermissionRequiredError,
    TaskCancelledError,
)
from modules.agent.executor import ToolExecutor
from modules.agent.history import ExecutionHistory
from modules.agent.models import (
    ExecutionRecord,
    PermissionRequest,
    PlanStep,
    StepStatus,
    TaskState,
    TaskStatus,
    utc_now,
)
from modules.agent.permissions import PermissionManager
from modules.agent.registry import ToolRegistry
from modules.agent.security import WorkspaceGuard
from modules.agent.state import TaskStateManager
from modules.agent.tools import (
    register_coding_tools,
    register_file_tools,
    register_research_tools,
    register_system_tools,
)


class AgentOrchestrator:
    """Coordinates planning, permissions, isolated execution, recovery, and state."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        executor: ToolExecutor,
        permission_manager: PermissionManager,
        state_manager: TaskStateManager,
        history: ExecutionHistory,
        planner: TaskPlanner,
    ) -> None:
        self.registry = registry
        self.executor = executor
        self.permission_manager = permission_manager
        self.state_manager = state_manager
        self.history = history
        self.planner = planner
        self._enabled: bool = True
        self._disabled_reason: str | None = None

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def disabled_reason(self) -> str | None:
        return self._disabled_reason

    def disable(self, reason: str = "Disabled by operator") -> list[str]:
        """Emergency safe shutdown: block new tasks, cancel active ones, deny pending approvals."""
        self._enabled = False
        self._disabled_reason = reason.strip() or "Disabled by operator"

        cancelled_ids: list[str] = []
        for task in self.state_manager.list_tasks():
            if task.status in {
                TaskStatus.PENDING,
                TaskStatus.RUNNING,
                TaskStatus.AWAITING_APPROVAL,
            }:
                self.cancel_task(task.task_id)
                cancelled_ids.append(task.task_id)

        for req in list(self.permission_manager.list_pending()):
            try:
                self.permission_manager.deny(
                    req.approval_id,
                    reason=f"Agent disabled: {self._disabled_reason}",
                )
            except Exception:
                pass

        return cancelled_ids

    def enable(self) -> None:
        """Re-enable agent execution after an explicit disable."""
        self._enabled = True
        self._disabled_reason = None

    def _assert_enabled(self) -> None:
        if not self._enabled:
            raise AgentDisabledError(
                f"Agent execution is disabled: {self._disabled_reason or 'kill switch active'}"
            )

    def list_agents(self) -> list[AgentProfile]:
        return list(self.planner.agents.values())

    def get_task(self, task_id: str) -> TaskState:
        return self.state_manager.get_task(task_id)

    def list_tasks(self) -> list[TaskState]:
        return self.state_manager.list_tasks()

    def get_task_history(self, task_id: str) -> list[ExecutionRecord]:
        self.state_manager.get_task(task_id)
        return self.history.for_task(task_id)

    def list_pending_approvals(self) -> list[PermissionRequest]:
        return self.permission_manager.list_pending()

    async def run_task(
        self,
        goal: str,
        *,
        agent_name: str | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> TaskState:
        self._assert_enabled()
        plan = self.planner.build_plan(
            goal,
            agent_name=agent_name,
            explicit_steps=steps,
        )
        state = self.state_manager.create_task(plan)
        return await self._execute_from_current_step(state)

    async def resume_task(self, task_id: str) -> TaskState:
        self._assert_enabled()
        state = self.state_manager.get_task(task_id)
        if state.status in {
            TaskStatus.COMPLETED,
            TaskStatus.CANCELLED,
            TaskStatus.DENIED,
        }:
            return state
        return await self._execute_from_current_step(state)

    async def approve_and_resume(
        self,
        approval_id: str,
        *,
        note: str | None = None,
    ) -> TaskState:
        self._assert_enabled()
        req = self.permission_manager.approve(approval_id, note=note)
        return await self.resume_task(req.task_id)

    def deny_approval(
        self,
        approval_id: str,
        *,
        reason: str | None = None,
    ) -> TaskState:
        req = self.permission_manager.deny(approval_id, reason=reason)
        state = self.state_manager.get_task(req.task_id)
        for step in state.plan.steps:
            if step.step_id == req.step_id:
                step.status = StepStatus.DENIED
                step.error = reason or "Permission denied by user"
        return self.state_manager.set_status(
            state.task_id,
            TaskStatus.DENIED,
            error=reason or f"Permission denied for tool '{req.tool_name}'",
            pending_approval_id=None,
        )

    def cancel_task(self, task_id: str) -> TaskState:
        state = self.state_manager.cancel(task_id)
        for step in state.plan.steps[state.current_step_index :]:
            if step.status in {
                StepStatus.PENDING,
                StepStatus.AWAITING_APPROVAL,
                StepStatus.RUNNING,
            }:
                step.status = StepStatus.CANCELLED
        return state

    async def _execute_from_current_step(self, state: TaskState) -> TaskState:
        agent = self.planner.get_agent(state.agent_name)
        cancel_event = self.state_manager.get_cancel_event(state.task_id)
        self.state_manager.set_status(
            state.task_id,
            TaskStatus.RUNNING,
            pending_approval_id=None,
        )

        steps = state.plan.steps
        while state.current_step_index < len(steps):
            if cancel_event.is_set():
                return self.cancel_task(state.task_id)

            step = steps[state.current_step_index]
            if step.status == StepStatus.COMPLETED:
                state.current_step_index += 1
                continue

            try:
                result = await self.executor.execute_step(
                    task_id=state.task_id,
                    step=step,
                    agent_allowlist=agent.allowed_tools,
                    cancel_event=cancel_event,
                )
            except PermissionRequiredError as error:
                return self.state_manager.set_status(
                    state.task_id,
                    TaskStatus.AWAITING_APPROVAL,
                    pending_approval_id=error.approval_id,
                )
            except PermissionDeniedError as error:
                return self.state_manager.set_status(
                    state.task_id,
                    TaskStatus.DENIED,
                    error=str(error),
                    pending_approval_id=None,
                )
            except TaskCancelledError:
                return self.cancel_task(state.task_id)
            except AgentError as error:
                # Error recovery: try explicit safe fallback step if configured.
                if step.fallback_tool:
                    recovered = await self._try_fallback(
                        state=state,
                        step=step,
                        agent=agent,
                        cancel_event=cancel_event,
                    )
                    if recovered is not None:
                        result = recovered
                    else:
                        return self.state_manager.set_status(
                            state.task_id,
                            TaskStatus.FAILED,
                            error=str(error),
                            pending_approval_id=None,
                        )
                else:
                    return self.state_manager.set_status(
                        state.task_id,
                        TaskStatus.FAILED,
                        error=str(error),
                        pending_approval_id=None,
                    )

            for flag in result.injection_flags:
                if flag not in state.injection_warnings:
                    state.injection_warnings.append(flag)

            state.current_step_index += 1
            state.updated_at = utc_now()

        final_summary = self._summarize_outputs(state)
        return self.state_manager.set_status(
            state.task_id,
            TaskStatus.COMPLETED,
            final_output=final_summary,
            pending_approval_id=None,
        )

    async def _try_fallback(
        self,
        *,
        state: TaskState,
        step: PlanStep,
        agent: AgentProfile,
        cancel_event: Any,
    ):
        assert step.fallback_tool is not None
        fallback_step = PlanStep(
            step_id=f"{step.step_id}-fallback",
            description=f"Fallback to {step.fallback_tool}",
            tool_name=step.fallback_tool,
            arguments=dict(step.fallback_arguments or {}),
            agent_name=step.agent_name,
            max_retries=0,
            timeout_seconds=step.timeout_seconds,
        )
        try:
            result = await self.executor.execute_step(
                task_id=state.task_id,
                step=fallback_step,
                agent_allowlist=agent.allowed_tools,
                cancel_event=cancel_event,
            )
            step.status = StepStatus.COMPLETED
            step.result = result
            step.error = None
            return result
        except Exception:
            return None

    @staticmethod
    def _summarize_outputs(state: TaskState) -> str:
        parts: list[str] = []
        for step in state.plan.steps:
            if step.result is not None:
                parts.append(f"[{step.step_id} | {step.tool_name}]\n{step.result.output_text}")
        return "\n\n".join(parts)


def build_default_agent_orchestrator(
    workspace_root: str | Path,
    *,
    knowledge_service: Any | None = None,
    model_router: Any | None = None,
    memory_service: Any | None = None,
    default_timeout_seconds: float = 15.0,
    max_retries_limit: int = 2,
) -> AgentOrchestrator:
    workspace = WorkspaceGuard(workspace_root)
    registry = ToolRegistry()

    allowed: set[str] = set()
    allowed.update(register_file_tools(registry, workspace))
    allowed.update(register_coding_tools(registry, workspace))
    allowed.update(
        register_research_tools(registry, knowledge_service=knowledge_service)
    )
    allowed.update(
        register_system_tools(
            registry,
            workspace,
            model_router=model_router,
            memory_service=memory_service,
            knowledge_service=knowledge_service,
        )
    )

    permissions = PermissionManager(allowed_tools=allowed)
    history = ExecutionHistory()
    state_manager = TaskStateManager()
    executor = ToolExecutor(
        registry=registry,
        permission_manager=permissions,
        history=history,
        default_timeout_seconds=default_timeout_seconds,
        max_retries_limit=max_retries_limit,
    )
    planner = TaskPlanner()

    return AgentOrchestrator(
        registry=registry,
        executor=executor,
        permission_manager=permissions,
        state_manager=state_manager,
        history=history,
        planner=planner,
    )
