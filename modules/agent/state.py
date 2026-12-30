import asyncio
import threading
from uuid import uuid4

from modules.agent.exceptions import TaskNotFoundError
from modules.agent.models import TaskPlan, TaskState, TaskStatus, utc_now


class TaskStateManager:
    """Manages lifecycle state and cooperative cancellation for agent tasks."""

    def __init__(self, *, max_tasks: int = 500) -> None:
        self.max_tasks = max_tasks
        self._tasks: dict[str, TaskState] = {}
        self._cancel_flags: dict[str, asyncio.Event] = {}
        self._lock = threading.RLock()

    def create_task(self, plan: TaskPlan) -> TaskState:
        with self._lock:
            if len(self._tasks) >= self.max_tasks:
                oldest = next(iter(self._tasks))
                del self._tasks[oldest]
                self._cancel_flags.pop(oldest, None)

            task_id = str(uuid4())
            state = TaskState(
                task_id=task_id,
                goal=plan.goal,
                agent_name=plan.agent_name,
                plan=plan,
                status=TaskStatus.PENDING,
            )
            self._tasks[task_id] = state
            self._cancel_flags[task_id] = asyncio.Event()
            return state

    def get_task(self, task_id: str) -> TaskState:
        with self._lock:
            state = self._tasks.get(task_id)
            if state is None:
                raise TaskNotFoundError(f"Agent task not found: '{task_id}'")
            return state

    def list_tasks(self) -> list[TaskState]:
        with self._lock:
            return list(self._tasks.values())

    def set_status(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        error: str | None = None,
        pending_approval_id: str | None = None,
        final_output: str | None = None,
    ) -> TaskState:
        with self._lock:
            state = self.get_task(task_id)
            state.status = status
            state.updated_at = utc_now()
            if error is not None:
                state.error = error
            state.pending_approval_id = pending_approval_id
            if final_output is not None:
                state.final_output = final_output
            return state

    def get_cancel_event(self, task_id: str) -> asyncio.Event:
        with self._lock:
            if task_id not in self._cancel_flags:
                raise TaskNotFoundError(f"Agent task not found: '{task_id}'")
            return self._cancel_flags[task_id]

    def cancel(self, task_id: str) -> TaskState:
        with self._lock:
            state = self.get_task(task_id)
            self._cancel_flags[task_id].set()
            if state.status not in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.DENIED,
            }:
                state.status = TaskStatus.CANCELLED
                state.pending_approval_id = None
                state.updated_at = utc_now()
            return state

    def is_cancelled(self, task_id: str) -> bool:
        with self._lock:
            event = self._cancel_flags.get(task_id)
            return event.is_set() if event is not None else False
