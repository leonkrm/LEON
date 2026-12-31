from collections.abc import Callable
from typing import Any

from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import (
    LeonAPIClient,
    LeonAPIError,
    LeonRequestCancelledError,
)
from apps.desktop.workers import AsyncTaskRunner, CancellationToken, TaskHandle


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "—", subtitle: str = "") -> None:
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(4)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("MutedLabel")
        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            "font-size: 20px; font-weight: 700; background: transparent;"
        )
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("MutedLabel")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_data(self, value: str, subtitle: str = "") -> None:
        self.value_label.setText(value)
        self.subtitle_label.setText(subtitle)


class HomeView(QWidget):
    """LEON Home dashboard with live system/model overview and quick actions."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_navigate: Callable[[str], None],
        on_error: Callable[[str], None],
        task_runner: AsyncTaskRunner | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_navigate = on_navigate
        self.on_error = on_error
        self.task_runner = task_runner or AsyncTaskRunner(self)
        self._refresh_handle: TaskHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        # Header
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("LEON Command Center")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Local-first Personal AI Companion & Autonomous Agent Platform"
        )
        subtitle.setObjectName("SectionSubtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_row.addLayout(title_col)
        header_row.addStretch()

        self.refresh_btn = QPushButton("Refresh Status")
        self.refresh_btn.clicked.connect(lambda _checked=False: self.refresh())
        header_row.addWidget(self.refresh_btn)
        root.addLayout(header_row)

        # Status Cards Grid
        grid = QGridLayout()
        grid.setSpacing(14)
        self.model_card = StatCard("AI Model", "Disconnected", "Checking LEON Core...")
        self.memory_card = StatCard("Persistent Memory", "—", "Sessions & long-term memories")
        self.knowledge_card = StatCard("Knowledge Base", "—", "Indexed PDF / TXT / MD")
        self.agent_card = StatCard("Autonomous Agents", "—", "Research, Coding, File, System")
        self.language_card = StatCard("Language System", "—", "ru · kk · en · ko · zh")
        self.speech_card = StatCard("Speech System", "—", "STT / TTS / Wake Word")

        grid.addWidget(self.model_card, 0, 0)
        grid.addWidget(self.memory_card, 0, 1)
        grid.addWidget(self.knowledge_card, 0, 2)
        grid.addWidget(self.agent_card, 1, 0)
        grid.addWidget(self.language_card, 1, 1)
        grid.addWidget(self.speech_card, 1, 2)
        root.addLayout(grid)

        # Quick Actions Card
        actions_card = QFrame()
        actions_card.setObjectName("Card")
        actions_layout = QVBoxLayout(actions_card)
        actions_layout.setContentsMargins(18, 16, 18, 16)
        actions_layout.setSpacing(12)

        actions_title = QLabel("Quick Launch")
        actions_title.setStyleSheet(
            "font-size: 14px; font-weight: 700; background: transparent;"
        )
        actions_layout.addWidget(actions_title)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.open_chat_btn = QPushButton("Open Chat")
        self.open_chat_btn.setObjectName("PrimaryButton")
        self.open_chat_btn.clicked.connect(lambda: self.on_navigate("chat"))

        self.open_kb_btn = QPushButton("Upload & Ask Books")
        self.open_kb_btn.clicked.connect(lambda: self.on_navigate("knowledge"))

        self.open_agents_btn = QPushButton("Run Agent Task")
        self.open_agents_btn.clicked.connect(lambda: self.on_navigate("agents"))

        self.open_memory_btn = QPushButton("Manage Memory")
        self.open_memory_btn.clicked.connect(lambda: self.on_navigate("memory"))

        self.open_settings_btn = QPushButton("System Settings")
        self.open_settings_btn.clicked.connect(lambda: self.on_navigate("settings"))

        for btn in (
            self.open_chat_btn,
            self.open_kb_btn,
            self.open_agents_btn,
            self.open_memory_btn,
            self.open_settings_btn,
        ):
            btn_row.addWidget(btn)
        btn_row.addStretch()
        actions_layout.addLayout(btn_row)

        root.addWidget(actions_card)
        root.addStretch()

    def _fetch_dashboard_snapshot(
        self,
        token: CancellationToken,
    ) -> dict[str, Any]:
        health = self.api.get_health(cancel_token=token)
        snapshot: dict[str, Any] = {"health": health}

        def _safe_fetch(fn: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
            if token.is_cancelled:
                raise LeonRequestCancelledError("Dashboard refresh cancelled")
            try:
                return fn()
            except LeonRequestCancelledError:
                raise
            except LeonAPIError:
                return None

        snapshot["memory"] = _safe_fetch(
            lambda: self.api.get_memory_stats(cancel_token=token)
        )
        snapshot["docs"] = _safe_fetch(
            lambda: self.api.list_documents(cancel_token=token)
        )
        agents = _safe_fetch(lambda: self.api.list_agents(cancel_token=token))
        approvals = (
            _safe_fetch(lambda: self.api.list_approvals(cancel_token=token))
            if agents is not None
            else None
        )
        snapshot["agents"] = (agents, approvals) if agents is not None and approvals is not None else None
        snapshot["languages"] = _safe_fetch(
            lambda: self.api.get_languages(cancel_token=token)
        )
        snapshot["speech"] = _safe_fetch(
            lambda: self.api.get_speech_status(cancel_token=token)
        )
        return snapshot

    def refresh(self, *, wait: bool = False) -> bool | TaskHandle:
        self.refresh_btn.setEnabled(False)
        handle_ref: list[TaskHandle] = []

        def _on_success(snapshot: dict[str, Any]) -> None:
            health = snapshot["health"]
            provider = health.get("provider", "unknown")
            model = health.get("model", "unknown")
            status = health.get("provider_status", "unavailable")
            self.model_card.set_data(f"{model}", f"{provider} · {status}")

            mem = snapshot.get("memory")
            if mem is not None:
                self.memory_card.set_data(
                    f"{mem.get('long_term_memories_count', 0)} memories",
                    f"{mem.get('sessions_count', 0)} sessions · {mem.get('messages_count', 0)} msgs",
                )
            else:
                self.memory_card.set_data("Unavailable", "Memory API unreachable")

            docs = snapshot.get("docs")
            if docs is not None:
                self.knowledge_card.set_data(
                    f"{docs.get('count', 0)} docs",
                    "Local RAG index ready",
                )
            else:
                self.knowledge_card.set_data("Unavailable", "Knowledge API unreachable")

            agents_pair = snapshot.get("agents")
            if agents_pair is not None:
                agents, approvals = agents_pair
                self.agent_card.set_data(
                    f"{len(agents.get('agents', []))} agents",
                    f"{approvals.get('count', 0)} pending approvals",
                )
            else:
                self.agent_card.set_data("Unavailable", "Agent API unreachable")

            langs = snapshot.get("languages")
            if langs is not None:
                pref = langs.get("user_preferred_language", "auto")
                codes = " · ".join(
                    item["code"] for item in langs.get("supported", [])
                )
                self.language_card.set_data(f"Pref: {pref}", codes or "5 languages")
            else:
                self.language_card.set_data("Unavailable", "Language API unreachable")

            speech = snapshot.get("speech")
            if speech is not None:
                tts_info = speech.get("tts", {})
                stt_info = speech.get("stt", {})
                self.speech_card.set_data(
                    tts_info.get("engine", "TTS"),
                    f"STT: {stt_info.get('engine', 'n/a')} · wake: Леон",
                )
            else:
                self.speech_card.set_data("Unavailable", "Speech API unreachable")

        def _on_error(error: Exception) -> None:
            self.model_card.set_data("Offline", str(error))
            self.on_error(str(error))

        def _on_finally() -> None:
            if handle_ref and self._refresh_handle is handle_ref[0]:
                self._refresh_handle = None
                self.refresh_btn.setEnabled(True)

        handle = self.task_runner.submit(
            self._fetch_dashboard_snapshot,
            label="Refreshing LEON status dashboard...",
            key="home_refresh",
            on_success=_on_success,
            on_error=_on_error,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._refresh_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle
