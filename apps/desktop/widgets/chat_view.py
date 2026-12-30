from collections.abc import Callable
import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient, LeonAPIError


class ChatView(QWidget):
    """Chat screen with persistent session sidebar, model/language selectors, and voice controls."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
        on_session_changed: Callable[[str | None], None] | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error
        self.on_session_changed = on_session_changed

        self.current_session_id: str | None = None
        self.voice_session_id: str | None = None
        self.last_assistant_message: str = ""
        self.last_response_language: str = "auto"
        self.auto_speak_enabled: bool = False
        self.require_wake_word: bool = False
        self._messages: list[dict[str, str]] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left Sidebar: Session History ---
        sidebar = QFrame()
        sidebar.setObjectName("Card")
        sidebar.setMinimumWidth(230)
        sidebar.setMaximumWidth(320)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(8)

        side_title = QLabel("Conversations")
        side_title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        side_layout.addWidget(side_title)

        btn_bar = QHBoxLayout()
        self.new_session_btn = QPushButton("+ New")
        self.new_session_btn.setObjectName("PrimaryButton")
        self.new_session_btn.clicked.connect(
            lambda _checked=False: self.create_new_session()
        )

        self.delete_session_btn = QPushButton("Delete")
        self.delete_session_btn.setObjectName("DangerButton")
        self.delete_session_btn.clicked.connect(
            lambda _checked=False: self.delete_selected_session()
        )

        btn_bar.addWidget(self.new_session_btn)
        btn_bar.addWidget(self.delete_session_btn)
        side_layout.addLayout(btn_bar)

        self.session_list = QListWidget()
        self.session_list.currentItemChanged.connect(self._on_session_item_selected)
        side_layout.addWidget(self.session_list)

        splitter.addWidget(sidebar)

        # --- Right Pane: Active Chat Workspace ---
        chat_pane = QWidget()
        pane_layout = QVBoxLayout(chat_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(10)

        # Top control bar (Model, Session Language, Voice Controls)
        top_bar = QFrame()
        top_bar.setObjectName("Card")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 10, 12, 10)
        top_layout.setSpacing(10)

        top_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(140)
        top_layout.addWidget(self.model_combo)

        top_layout.addWidget(QLabel("Language:"))
        self.language_combo = QComboBox()
        self.language_combo.addItems(["auto", "ru", "kk", "en", "ko", "zh"])
        self.language_combo.currentTextChanged.connect(self._on_session_language_changed)
        top_layout.addWidget(self.language_combo)

        top_layout.addStretch()

        self.voice_listen_btn = QPushButton("Voice Input")
        self.voice_listen_btn.clicked.connect(
            lambda _checked=False: self.trigger_voice_listen()
        )
        top_layout.addWidget(self.voice_listen_btn)

        self.speak_reply_btn = QPushButton("Speak Reply")
        self.speak_reply_btn.clicked.connect(
            lambda _checked=False: self.speak_last_reply()
        )
        top_layout.addWidget(self.speak_reply_btn)

        self.stop_voice_btn = QPushButton("Stop Audio")
        self.stop_voice_btn.clicked.connect(
            lambda _checked=False: self.stop_voice_playback()
        )
        top_layout.addWidget(self.stop_voice_btn)

        pane_layout.addWidget(top_bar)

        # Status subtitle
        self.session_meta_label = QLabel("No active session — send a message to start")
        self.session_meta_label.setObjectName("MutedLabel")
        pane_layout.addWidget(self.session_meta_label)

        # Messages viewport
        self.transcript_view = QTextBrowser()
        self.transcript_view.setOpenExternalLinks(False)
        pane_layout.addWidget(self.transcript_view, stretch=1)

        # Composer row
        composer_row = QHBoxLayout()
        composer_row.setSpacing(8)
        self.message_input = QLineEdit()
        self.message_input.setPlaceholderText(
            "Message LEON (ru / kk / en / ko / zh)..."
        )
        self.message_input.returnPressed.connect(lambda: self.send_message())
        composer_row.addWidget(self.message_input, stretch=1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("PrimaryButton")
        self.send_btn.clicked.connect(
            lambda _checked=False: self.send_message()
        )
        composer_row.addWidget(self.send_btn)
        pane_layout.addLayout(composer_row)

        splitter.addWidget(chat_pane)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

    def refresh_models(self) -> None:
        try:
            data = self.api.get_models()
        except LeonAPIError:
            return

        active_model = data.get("active_model", "qwen3:8b")
        models: list[str] = []
        for prov_name, prov in data.get("providers", {}).items():
            if not prov.get("enabled", True):
                continue
            for m in prov.get("models", []):
                label = m if prov_name == data.get("active_provider") else f"{prov_name}/{m}"
                if label not in models:
                    models.append(label)

        if active_model and active_model not in models:
            models.insert(0, active_model)

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models or ["qwen3:8b"])
        idx = self.model_combo.findText(active_model)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)

    def refresh_sessions(self, *, select_session_id: str | None = None) -> None:
        try:
            data = self.api.list_sessions()
        except LeonAPIError as error:
            self.on_error(str(error))
            return

        target_id = select_session_id or self.current_session_id
        self.session_list.blockSignals(True)
        self.session_list.clear()

        selected_row = -1
        for idx, item in enumerate(data.get("sessions", [])):
            sid = item["session_id"]
            lang = item.get("language", "auto")
            short_id = sid[:8]
            label = f"{item.get('title') or f'Session {short_id}'} [{lang}]"
            list_item = QListWidgetItem(label)
            list_item.setData(Qt.ItemDataRole.UserRole, sid)
            self.session_list.addItem(list_item)
            if sid == target_id:
                selected_row = idx

        self.session_list.blockSignals(False)

        if selected_row >= 0:
            self.session_list.setCurrentRow(selected_row)
            self.load_session(target_id)  # type: ignore[arg-type]

    def create_new_session(self) -> str | None:
        lang = self.language_combo.currentText() or "auto"
        try:
            created = self.api.create_session(language=lang)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        sid = created["session_id"]
        self.current_session_id = sid
        self._messages = []
        self._render_messages()
        self.session_meta_label.setText(f"Active session: {sid[:8]} · language={lang}")
        self.refresh_sessions(select_session_id=sid)
        if self.on_session_changed:
            self.on_session_changed(sid)
        return sid

    def delete_selected_session(self) -> bool:
        sid = self.current_session_id
        if not sid:
            return False
        try:
            self.api.delete_session(sid)
        except LeonAPIError as error:
            self.on_error(str(error))
            return False

        self.current_session_id = None
        self._messages = []
        self._render_messages()
        self.session_meta_label.setText("Session deleted — start a new conversation")
        self.refresh_sessions()
        if self.on_session_changed:
            self.on_session_changed(None)
        return True

    def load_session(self, session_id: str) -> None:
        try:
            data = self.api.get_session_messages(session_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return

        self.current_session_id = session_id
        self._messages = list(data.get("messages", []))
        session_lang = data.get("language", "auto")

        self.language_combo.blockSignals(True)
        idx = self.language_combo.findText(session_lang)
        if idx >= 0:
            self.language_combo.setCurrentIndex(idx)
        self.language_combo.blockSignals(False)

        self.session_meta_label.setText(
            f"Session: {session_id[:8]} · language={session_lang} · {len(self._messages)} messages"
        )
        self._render_messages()
        if self.on_session_changed:
            self.on_session_changed(session_id)

    def _on_session_item_selected(
        self,
        current: QListWidgetItem | None,
        _: QListWidgetItem | None,
    ) -> None:
        if current is None:
            return
        sid = current.data(Qt.ItemDataRole.UserRole)
        if sid and sid != self.current_session_id:
            self.load_session(sid)

    def _on_session_language_changed(self, language: str) -> None:
        if not self.current_session_id or not language:
            return
        try:
            self.api.set_session_language(self.current_session_id, language)
            self.session_meta_label.setText(
                f"Session: {self.current_session_id[:8]} · language={language}"
            )
        except LeonAPIError as error:
            self.on_error(str(error))

    def send_message(self, text_override: str | None = None) -> dict | None:
        text = (
            text_override
            if text_override is not None
            else self.message_input.text()
        ).strip()
        if not text:
            return None

        selected_model = self.model_combo.currentText().strip() or None
        selected_lang = self.language_combo.currentText().strip() or "auto"

        self.send_btn.setEnabled(False)
        try:
            reply = self.api.chat(
                text,
                session_id=self.current_session_id,
                language=selected_lang,
                model=selected_model,
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        finally:
            self.send_btn.setEnabled(True)

        self.message_input.clear()
        new_sid = reply["session_id"]
        is_new = new_sid != self.current_session_id
        self.current_session_id = new_sid
        self.last_assistant_message = reply.get("message", "")
        self.last_response_language = reply.get("language", "auto")

        self._messages.append({"role": "user", "content": text})
        self._messages.append(
            {
                "role": "assistant",
                "content": self.last_assistant_message,
                "meta": f"{reply.get('provider')}/{reply.get('model')} · lang={self.last_response_language}",
            }
        )
        self._render_messages()
        self.session_meta_label.setText(
            f"Session: {new_sid[:8]} · model={reply.get('model')} · lang={self.last_response_language}"
        )

        if is_new:
            self.refresh_sessions(select_session_id=new_sid)
        if self.on_session_changed:
            self.on_session_changed(new_sid)

        if self.auto_speak_enabled and self.last_assistant_message:
            self.speak_last_reply()

        return reply

    def _ensure_voice_session(self) -> str | None:
        if self.voice_session_id:
            return self.voice_session_id
        try:
            created = self.api.create_voice_session(
                language=self.language_combo.currentText() or "auto",
                require_wake_word=self.require_wake_word,
                chat_session_id=self.current_session_id,
            )
            self.voice_session_id = created["voice_session_id"]
            return self.voice_session_id
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

    def trigger_voice_listen(self, *, duration_seconds: float = 3.0) -> dict | None:
        vsid = self._ensure_voice_session()
        if not vsid:
            return None
        try:
            turn = self.api.listen_voice_turn(
                vsid,
                duration_seconds=duration_seconds,
                play_audio=True,
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        if turn.get("chat_session_id"):
            self.current_session_id = turn["chat_session_id"]
        if turn.get("transcript"):
            self._messages.append({"role": "user", "content": f"[Voice] {turn['transcript']}"})
        if turn.get("response_text"):
            self.last_assistant_message = turn["response_text"]
            self.last_response_language = turn.get("response_language", "auto")
            self._messages.append(
                {
                    "role": "assistant",
                    "content": turn["response_text"],
                    "meta": f"voice · lang={self.last_response_language}",
                }
            )
        self._render_messages()
        return turn

    def speak_last_reply(self) -> dict | None:
        if not self.last_assistant_message:
            self.on_error("No LEON response to speak yet.")
            return None
        try:
            synth = self.api.synthesize_speech(
                self.last_assistant_message,
                language=self.last_response_language or "auto",
            )
            self.session_meta_label.setText(
                f"Voice synthesized ({synth.get('engine')} · {synth.get('language')} · "
                f"{synth.get('duration_seconds', 0):.2f}s)"
            )
            return synth
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

    def stop_voice_playback(self) -> bool:
        if not self.voice_session_id:
            return False
        try:
            self.api.stop_voice_playback(self.voice_session_id)
            self.session_meta_label.setText("Voice playback stopped")
            return True
        except LeonAPIError as error:
            self.on_error(str(error))
            return False

    def _render_messages(self) -> None:
        if not self._messages:
            self.transcript_view.setHtml(
                "<div style='color:#8892A2; padding:24px; text-align:center;'>"
                "<b>LEON is ready.</b><br/>Start a conversation or select a session from history."
                "</div>"
            )
            return

        blocks: list[str] = []
        for msg in self._messages:
            role = msg.get("role", "user")
            escaped = html.escape(msg.get("content", "")).replace("\n", "<br/>")
            if role == "user":
                blocks.append(
                    "<div style='margin:8px 0; padding:10px 14px; border-radius:10px; "
                    "border-left:3px solid #6B778A;'>"
                    "<b>You</b><br/>"
                    f"{escaped}</div>"
                )
            else:
                meta = html.escape(msg.get("meta", "LEON"))
                blocks.append(
                    "<div style='margin:8px 0; padding:10px 14px; border-radius:10px; "
                    "border-left:3px solid #E5A93B;'>"
                    f"<b>LEON</b> <span style='color:#8892A2; font-size:11px;'>({meta})</span><br/>"
                    f"{escaped}</div>"
                )

        self.transcript_view.setHtml("".join(blocks))
        sb = self.transcript_view.verticalScrollBar()
        sb.setValue(sb.maximum())
