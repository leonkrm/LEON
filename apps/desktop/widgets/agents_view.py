from collections.abc import Callable
import html
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient
from apps.desktop.workers import AsyncTaskRunner, CancellationToken, TaskHandle


class AgentsView(QWidget):
    """Autonomous Agent launcher, live task progress viewer, and approval console."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
        task_runner: AsyncTaskRunner | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error
        self.task_runner = task_runner or AsyncTaskRunner(self)
        self.selected_task_id: str | None = None
        self.pending_approval_id: str | None = None
        self._active_handle: TaskHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("Autonomous Agents & Task Monitor")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Launch safe Research, Coding, File, and System tasks with explicit approval for write actions"
        )
        subtitle.setObjectName("SectionSubtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        # Launcher Row
        launch_card = QFrame()
        launch_card.setObjectName("Card")
        launch_layout = QHBoxLayout(launch_card)
        launch_layout.setContentsMargins(12, 10, 12, 10)
        launch_layout.setSpacing(8)

        self.agent_combo = QComboBox()
        self.agent_combo.addItems(["auto", "research", "coding", "file", "system"])
        launch_layout.addWidget(self.agent_combo)

        self.goal_input = QLineEdit()
        self.goal_input.setPlaceholderText("Describe a safe task for LEON agents...")
        self.goal_input.returnPressed.connect(lambda: self.run_task())
        launch_layout.addWidget(self.goal_input, stretch=1)

        self.run_btn = QPushButton("Run Agent")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(lambda _checked=False: self.run_task())
        launch_layout.addWidget(self.run_btn)

        self.cancel_run_btn = QPushButton("Cancel Request")
        self.cancel_run_btn.setObjectName("DangerButton")
        self.cancel_run_btn.setVisible(False)
        self.cancel_run_btn.setEnabled(False)
        self.cancel_run_btn.clicked.connect(
            lambda _checked=False: self.cancel_active_request()
        )
        launch_layout.addWidget(self.cancel_run_btn)
        root.addWidget(launch_card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        # Approval Bar (shown when an action awaits explicit user confirmation)
        self.approval_bar = QFrame()
        self.approval_bar.setObjectName("SourceCard")
        app_layout = QHBoxLayout(self.approval_bar)
        app_layout.setContentsMargins(12, 10, 12, 10)
        self.approval_label = QLabel("Pending approval")
        app_layout.addWidget(self.approval_label, stretch=1)

        self.approve_btn = QPushButton("Approve & Resume")
        self.approve_btn.setObjectName("PrimaryButton")
        self.approve_btn.clicked.connect(
            lambda _checked=False: self.approve_pending()
        )
        app_layout.addWidget(self.approve_btn)

        self.deny_btn = QPushButton("Deny")
        self.deny_btn.setObjectName("DangerButton")
        self.deny_btn.clicked.connect(
            lambda _checked=False: self.deny_pending()
        )
        app_layout.addWidget(self.deny_btn)

        self.approval_bar.setVisible(False)
        root.addWidget(self.approval_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, stretch=1)

        # Left: Task History List
        tasks_card = QFrame()
        tasks_card.setObjectName("Card")
        tasks_layout = QVBoxLayout(tasks_card)
        tasks_layout.setContentsMargins(12, 12, 12, 12)
        tasks_layout.addWidget(QLabel("Tasks"))

        self.tasks_list = QListWidget()
        self.tasks_list.currentItemChanged.connect(self._on_task_selected)
        tasks_layout.addWidget(self.tasks_list)

        self.cancel_task_btn = QPushButton("Cancel Selected Task")
        self.cancel_task_btn.setObjectName("DangerButton")
        self.cancel_task_btn.clicked.connect(
            lambda _checked=False: self.cancel_selected_task()
        )
        tasks_layout.addWidget(self.cancel_task_btn)
        splitter.addWidget(tasks_card)

        # Right: Task Step Details
        detail_card = QFrame()
        detail_card.setObjectName("Card")
        detail_layout = QVBoxLayout(detail_card)
        detail_layout.setContentsMargins(12, 12, 12, 12)
        detail_layout.addWidget(QLabel("Execution Steps & Output"))

        self.steps_detail = QTextBrowser()
        detail_layout.addWidget(self.steps_detail)
        splitter.addWidget(detail_card)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

    def _set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)
        self.approve_btn.setEnabled(not busy)
        self.deny_btn.setEnabled(not busy)
        self.cancel_run_btn.setVisible(busy)
        self.cancel_run_btn.setEnabled(busy)
        self.progress_bar.setVisible(busy)

    def cancel_active_request(self) -> bool:
        if self._active_handle is not None and not self._active_handle.is_done:
            return self.task_runner.cancel_handle(self._active_handle)
        return False

    def refresh(self, *, wait: bool = False) -> TaskHandle:
        def _fetch(token: CancellationToken) -> tuple[dict[str, Any], dict[str, Any]]:
            tasks_data = self.api.list_tasks(cancel_token=token)
            approvals_data = self.api.list_approvals(cancel_token=token)
            return tasks_data, approvals_data

        def _on_success(payload: tuple[dict[str, Any], dict[str, Any]]) -> None:
            tasks_data, approvals_data = payload
            self.tasks_list.blockSignals(True)
            self.tasks_list.clear()
            for task in tasks_data.get("tasks", []):
                label = f"[{task['status']}] ({task['agent_name']}) {task['goal'][:48]}"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, task["task_id"])
                self.tasks_list.addItem(item)
            self.tasks_list.blockSignals(False)

            pending = approvals_data.get("approvals", [])
            if pending:
                req = pending[0]
                self.pending_approval_id = req["approval_id"]
                self.approval_label.setText(
                    f"Approval required: {req['tool_name']} ({req['access_mode']}) — {req['arguments']}"
                )
                self.approval_bar.setVisible(True)
            else:
                self.pending_approval_id = None
                self.approval_bar.setVisible(False)

        handle = self.task_runner.submit(
            _fetch,
            label="Refreshing agent tasks and approvals...",
            key="agents_refresh",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

    def run_task(
        self,
        goal_override: str | None = None,
        *,
        agent_override: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        goal = (
            goal_override if goal_override is not None else self.goal_input.text()
        ).strip()
        if not goal:
            return None

        agent_choice = (
            agent_override
            if agent_override is not None
            else self.agent_combo.currentText()
        )
        agent_name = None if agent_choice == "auto" else agent_choice

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(state: dict[str, Any]) -> None:
            self.goal_input.clear()
            self.selected_task_id = state["task_id"]
            self._render_task(state)
            self.refresh()

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.run_agent_task(
                goal,
                agent_name=agent_name,
                steps=steps,
                cancel_token=token,
            ),
            label="Running autonomous agent task...",
            key="agents_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            self.task_runner.wait_for_all()
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def approve_pending(self, *, wait: bool = False) -> dict | TaskHandle | None:
        approval_id = self.pending_approval_id
        if not approval_id:
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(state: dict[str, Any]) -> None:
            self.selected_task_id = state["task_id"]
            self._render_task(state)
            self.refresh()

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.approve_action(
                approval_id,
                cancel_token=token,
            ),
            label="Approving and resuming agent task...",
            key="agents_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            self.task_runner.wait_for_all()
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def deny_pending(self, *, wait: bool = False) -> dict | TaskHandle | None:
        approval_id = self.pending_approval_id
        if not approval_id:
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(state: dict[str, Any]) -> None:
            self.selected_task_id = state["task_id"]
            self._render_task(state)
            self.refresh()

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.deny_action(
                approval_id,
                note="Denied in Desktop UI",
                cancel_token=token,
            ),
            label="Denying agent approval request...",
            key="agents_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            self.task_runner.wait_for_all()
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def cancel_selected_task(self, *, wait: bool = False) -> dict | TaskHandle | None:
        task_id = self.selected_task_id
        if not task_id:
            return None

        self.cancel_task_btn.setEnabled(False)

        def _on_success(state: dict[str, Any]) -> None:
            self._render_task(state)
            self.refresh()

        handle = self.task_runner.submit(
            lambda token: self.api.cancel_task(task_id, cancel_token=token),
            label="Cancelling selected agent task...",
            key="agents_cancel_task",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.cancel_task_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            self.task_runner.wait_for_all()
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def _on_task_selected(
        self,
        current: QListWidgetItem | None,
        _: QListWidgetItem | None,
    ) -> None:
        if current is None:
            return
        task_id = current.data(Qt.ItemDataRole.UserRole)
        if not task_id:
            return

        def _on_success(state: dict[str, Any]) -> None:
            self.selected_task_id = task_id
            self._render_task(state)

        self.task_runner.submit(
            lambda token: self.api.get_task(task_id, cancel_token=token),
            label=f"Loading task {str(task_id)[:8]}...",
            key="agents_get_task",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )

    def _render_task(self, state: dict) -> None:
        task_id = html.escape(str(state.get("task_id", ""))[:8])
        agent_name = html.escape(str(state.get("agent_name", "")))
        status = html.escape(str(state.get("status", "")))
        goal = html.escape(str(state.get("goal", "")))
        lines = [
            f"<h3>Task {task_id} · {agent_name} · [{status}]</h3>",
            f"<p><b>Goal:</b> {goal}</p>",
        ]
        if state.get("error"):
            err = html.escape(str(state["error"]))
            lines.append(f"<p style='color:#F06A6A;'><b>Error:</b> {err}</p>")

        lines.append("<ul>")
        for step in state.get("steps", []):
            sid = html.escape(str(step.get("step_id", "")))
            tool = html.escape(str(step.get("tool_name", "")))
            s_status = html.escape(str(step.get("status", "")))
            attempts = int(step.get("attempts", 0))
            lines.append(
                f"<li><b>{sid}</b> ({tool}) — "
                f"<i>{s_status}</i> (attempts={attempts})</li>"
            )
        lines.append("</ul>")

        if state.get("final_output"):
            out = html.escape(str(state["final_output"])[:2000])
            lines.append(f"<pre>{out}</pre>")

        self.steps_detail.setHtml("".join(lines))
