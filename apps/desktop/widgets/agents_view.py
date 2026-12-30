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

from apps.desktop.api_client import LeonAPIClient, LeonAPIError


class AgentsView(QWidget):
    """Autonomous Agent launcher, live task progress viewer, and approval console."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error
        self.selected_task_id: str | None = None
        self.pending_approval_id: str | None = None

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
        root.addWidget(launch_card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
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

    def refresh(self) -> None:
        try:
            tasks_data = self.api.list_tasks()
            approvals_data = self.api.list_approvals()
        except LeonAPIError as error:
            self.on_error(str(error))
            return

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

    def run_task(
        self,
        goal_override: str | None = None,
        *,
        agent_override: str | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> dict | None:
        goal = (goal_override if goal_override is not None else self.goal_input.text()).strip()
        if not goal:
            return None

        agent_choice = (
            agent_override
            if agent_override is not None
            else self.agent_combo.currentText()
        )
        agent_name = None if agent_choice == "auto" else agent_choice

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(40)
        try:
            state = self.api.run_agent_task(
                goal,
                agent_name=agent_name,
                steps=steps,
            )
        except LeonAPIError as error:
            self.progress_bar.setVisible(False)
            self.on_error(str(error))
            return None

        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.goal_input.clear()
        self.selected_task_id = state["task_id"]
        self._render_task(state)
        self.refresh()
        return state

    def approve_pending(self) -> dict | None:
        if not self.pending_approval_id:
            return None
        try:
            state = self.api.approve_action(self.pending_approval_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self.selected_task_id = state["task_id"]
        self._render_task(state)
        self.refresh()
        return state

    def deny_pending(self) -> dict | None:
        if not self.pending_approval_id:
            return None
        try:
            state = self.api.deny_action(
                self.pending_approval_id,
                note="Denied in Desktop UI",
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self.selected_task_id = state["task_id"]
        self._render_task(state)
        self.refresh()
        return state

    def cancel_selected_task(self) -> dict | None:
        if not self.selected_task_id:
            return None
        try:
            state = self.api.cancel_task(self.selected_task_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self._render_task(state)
        self.refresh()
        return state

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
        try:
            state = self.api.get_task(task_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return
        self.selected_task_id = task_id
        self._render_task(state)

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
