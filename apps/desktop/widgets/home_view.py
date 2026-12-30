from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient, LeonAPIError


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
        self.value_label.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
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
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_navigate = on_navigate
        self.on_error = on_error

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
        self.refresh_btn.clicked.connect(self.refresh)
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
        actions_title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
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

    def refresh(self) -> bool:
        try:
            health = self.api.get_health()
        except LeonAPIError as error:
            self.model_card.set_data("Offline", str(error))
            self.on_error(str(error))
            return False

        provider = health.get("provider", "unknown")
        model = health.get("model", "unknown")
        status = health.get("provider_status", "unavailable")
        self.model_card.set_data(
            f"{model}",
            f"{provider} · {status}",
        )

        try:
            mem = self.api.get_memory_stats()
            self.memory_card.set_data(
                f"{mem.get('long_term_memories_count', 0)} memories",
                f"{mem.get('sessions_count', 0)} sessions · {mem.get('messages_count', 0)} msgs",
            )
        except LeonAPIError:
            self.memory_card.set_data("Unavailable", "Memory API unreachable")

        try:
            docs = self.api.list_documents()
            self.knowledge_card.set_data(
                f"{docs.get('count', 0)} docs",
                "Local RAG index ready",
            )
        except LeonAPIError:
            self.knowledge_card.set_data("Unavailable", "Knowledge API unreachable")

        try:
            agents = self.api.list_agents()
            approvals = self.api.list_approvals()
            self.agent_card.set_data(
                f"{len(agents.get('agents', []))} agents",
                f"{approvals.get('count', 0)} pending approvals",
            )
        except LeonAPIError:
            self.agent_card.set_data("Unavailable", "Agent API unreachable")

        try:
            langs = self.api.get_languages()
            pref = langs.get("user_preferred_language", "auto")
            codes = " · ".join(
                item["code"] for item in langs.get("supported", [])
            )
            self.language_card.set_data(f"Pref: {pref}", codes or "5 languages")
        except LeonAPIError:
            self.language_card.set_data("Unavailable", "Language API unreachable")

        try:
            speech = self.api.get_speech_status()
            tts_info = speech.get("tts", {})
            stt_info = speech.get("stt", {})
            self.speech_card.set_data(
                tts_info.get("engine", "TTS"),
                f"STT: {stt_info.get('engine', 'n/a')} · wake: Леон",
            )
        except LeonAPIError:
            self.speech_card.set_data("Unavailable", "Speech API unreachable")

        return True
