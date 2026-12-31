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
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient
from apps.desktop.workers import AsyncTaskRunner, CancellationToken, TaskHandle


class ChatView(QWidget):
    """Chat screen with persistent session sidebar, model/language selectors, and voice controls."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
        on_session_changed: Callable[[str | None], None] | None = None,
        task_runner: AsyncTaskRunner | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error
        self.on_session_changed = on_session_changed
        self.task_runner = task_runner or AsyncTaskRunner(self)

        self.current_session_id: str | None = None
        self.voice_session_id: str | None = None
        self.last_assistant_message: str = ""
        self.last_response_language: str = "auto"
        self.auto_speak_enabled: bool = False
        self.require_wake_word: bool = False
        self._messages: list[dict[str, str]] = []

        self._chat_handle: TaskHandle | None = None
        self._voice_handle: TaskHandle | None = None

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
        side_title.setStyleSheet(
            "font-size: 14px; font-weight: 700; background: transparent;"
        )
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

        self.cancel_send_btn = QPushButton("Cancel")
        self.cancel_send_btn.setObjectName("DangerButton")
        self.cancel_send_btn.setVisible(False)
        self.cancel_send_btn.setEnabled(False)
        self.cancel_send_btn.clicked.connect(
            lambda _checked=False: self.cancel_active_request()
        )
        composer_row.addWidget(self.cancel_send_btn)
        pane_layout.addLayout(composer_row)

        splitter.addWidget(chat_pane)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

    def _set_composer_busy(
        self,
        busy: bool,
        *,
        status_text: str | None = None,
    ) -> None:
        self.send_btn.setEnabled(not busy)
        self.message_input.setEnabled(not busy)
        self.voice_listen_btn.setEnabled(not busy)
        self.new_session_btn.setEnabled(not busy)
        self.delete_session_btn.setEnabled(not busy)
        self.cancel_send_btn.setVisible(busy)
        self.cancel_send_btn.setEnabled(busy)
        if status_text is not None:
            self.session_meta_label.setText(status_text)

    def cancel_active_request(self) -> bool:
        cancelled = False
        if self._chat_handle is not None and not self._chat_handle.is_done:
            self.task_runner.cancel_handle(self._chat_handle)
            cancelled = True
        if self._voice_handle is not None and not self._voice_handle.is_done:
            self.task_runner.cancel_handle(self._voice_handle)
            cancelled = True
        return cancelled

    def refresh_models(self, *, wait: bool = False) -> TaskHandle:
        def _on_success(data: dict[str, Any]) -> None:
            active_model = data.get("active_model", "qwen3:8b")
            models: list[str] = []
            for prov_name, prov in data.get("providers", {}).items():
                if not prov.get("enabled", True):
                    continue
                for m in prov.get("models", []):
                    label = (
                        m
                        if prov_name == data.get("active_provider")
                        else f"{prov_name}/{m}"
                    )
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

        handle = self.task_runner.submit(
            lambda token: self.api.get_models(cancel_token=token),
            label="Loading available models...",
            key="chat_models",
            on_success=_on_success,
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

    def refresh_sessions(
        self,
        *,
        select_session_id: str | None = None,
        load_selected: bool = True,
        wait: bool = False,
    ) -> TaskHandle:
        def _on_success(data: dict[str, Any]) -> None:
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

            if selected_row >= 0:
                self.session_list.setCurrentRow(selected_row)
            self.session_list.blockSignals(False)

            if load_selected and selected_row >= 0 and target_id:
                self.load_session(target_id)

        handle = self.task_runner.submit(
            lambda token: self.api.list_sessions(cancel_token=token),
            label="Loading conversation history...",
            key="chat_sessions",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

    def create_new_session(self, *, wait: bool = False) -> str | TaskHandle | None:
        lang = self.language_combo.currentText() or "auto"
        self.new_session_btn.setEnabled(False)

        def _on_success(created: dict[str, Any]) -> None:
            sid = created["session_id"]
            self.current_session_id = sid
            self._messages = []
            self._render_messages()
            self.session_meta_label.setText(
                f"Active session: {sid[:8]} · language={lang}"
            )
            self.refresh_sessions(select_session_id=sid, load_selected=False)
            if self.on_session_changed:
                self.on_session_changed(sid)

        handle = self.task_runner.submit(
            lambda token: self.api.create_session(language=lang, cancel_token=token),
            label="Creating new conversation...",
            key="chat_create_session",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.new_session_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            if handle.error is None and not handle.was_cancelled and isinstance(handle.result, dict):
                return handle.result.get("session_id")
            return None
        return handle

    def delete_selected_session(self, *, wait: bool = False) -> bool | TaskHandle:
        sid = self.current_session_id
        if not sid:
            return False
        self.delete_session_btn.setEnabled(False)

        def _on_success(_: dict[str, Any]) -> None:
            self.current_session_id = None
            self._messages = []
            self._render_messages()
            self.session_meta_label.setText(
                "Session deleted — start a new conversation"
            )
            self.refresh_sessions(load_selected=False)
            if self.on_session_changed:
                self.on_session_changed(None)

        handle = self.task_runner.submit(
            lambda token: self.api.delete_session(sid, cancel_token=token),
            label="Deleting conversation...",
            key="chat_delete_session",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.delete_session_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle

    def load_session(self, session_id: str, *, wait: bool = False) -> TaskHandle:
        def _on_success(data: dict[str, Any]) -> None:
            self.current_session_id = session_id
            self._messages = list(data.get("messages", []))
            session_lang = data.get("language", "auto")

            self.language_combo.blockSignals(True)
            idx = self.language_combo.findText(session_lang)
            if idx >= 0:
                self.language_combo.setCurrentIndex(idx)
            self.language_combo.blockSignals(False)

            self.session_meta_label.setText(
                f"Session: {session_id[:8]} · language={session_lang} · "
                f"{len(self._messages)} messages"
            )
            self._render_messages()
            if self.on_session_changed:
                self.on_session_changed(session_id)

        handle = self.task_runner.submit(
            lambda token: self.api.get_session_messages(
                session_id,
                cancel_token=token,
            ),
            label=f"Loading session {session_id[:8]}...",
            key="chat_load_session",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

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
        sid = self.current_session_id
        if not sid or not language:
            return

        def _on_success(_: dict[str, Any]) -> None:
            if self.current_session_id == sid:
                self.session_meta_label.setText(
                    f"Session: {sid[:8]} · language={language}"
                )

        self.task_runner.submit(
            lambda token: self.api.set_session_language(
                sid,
                language,
                cancel_token=token,
            ),
            label=f"Updating session language ({language})...",
            key="chat_session_language",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )

    def send_message(
        self,
        text_override: str | None = None,
        *,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        if self._chat_handle is not None and not self._chat_handle.is_done:
            return None

        text = (
            text_override
            if text_override is not None
            else self.message_input.text()
        ).strip()
        if not text:
            return None

        selected_model = self.model_combo.currentText().strip() or None
        selected_lang = self.language_combo.currentText().strip() or "auto"
        session_id = self.current_session_id
        previous_meta = self.session_meta_label.text()

        self._set_composer_busy(True, status_text="LEON is thinking...")
        handle_ref: list[TaskHandle] = []

        def _on_success(reply: dict[str, Any]) -> None:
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
                    "meta": (
                        f"{reply.get('provider')}/{reply.get('model')} · "
                        f"lang={self.last_response_language}"
                    ),
                }
            )
            self._render_messages()
            self.session_meta_label.setText(
                f"Session: {new_sid[:8]} · model={reply.get('model')} · "
                f"lang={self.last_response_language}"
            )

            if is_new:
                self.refresh_sessions(
                    select_session_id=new_sid,
                    load_selected=False,
                )
            if self.on_session_changed:
                self.on_session_changed(new_sid)

            if self.auto_speak_enabled and self.last_assistant_message:
                self.speak_last_reply()

        def _on_error(error: Exception) -> None:
            self.session_meta_label.setText(previous_meta)
            self.on_error(str(error))

        def _on_cancelled() -> None:
            self.session_meta_label.setText("Request cancelled")

        def _on_finally() -> None:
            if handle_ref and self._chat_handle is handle_ref[0]:
                self._chat_handle = None
                self._set_composer_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.chat(
                text,
                session_id=session_id,
                language=selected_lang,
                model=selected_model,
                cancel_token=token,
            ),
            label="Waiting for LEON reply...",
            key="chat_send",
            on_success=_on_success,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._chat_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            if handle.error is None and not handle.was_cancelled:
                return handle.result
            return None
        return handle

    def trigger_voice_listen(
        self,
        *,
        duration_seconds: float = 3.0,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        if self._voice_handle is not None and not self._voice_handle.is_done:
            return None

        existing_vsid = self.voice_session_id
        selected_lang = self.language_combo.currentText() or "auto"
        require_wake_word = self.require_wake_word
        chat_sid = self.current_session_id
        previous_meta = self.session_meta_label.text()

        self._set_composer_busy(True, status_text="Listening for voice input...")
        handle_ref: list[TaskHandle] = []

        def _voice_worker(token: CancellationToken) -> tuple[str, dict[str, Any]]:
            vsid = existing_vsid
            if not vsid:
                created = self.api.create_voice_session(
                    language=selected_lang,
                    require_wake_word=require_wake_word,
                    chat_session_id=chat_sid,
                    cancel_token=token,
                )
                vsid = created["voice_session_id"]
            turn = self.api.listen_voice_turn(
                vsid,
                duration_seconds=duration_seconds,
                play_audio=True,
                cancel_token=token,
            )
            return vsid, turn

        def _on_success(payload: tuple[str, dict[str, Any]]) -> None:
            vsid, turn = payload
            self.voice_session_id = vsid
            if turn.get("chat_session_id"):
                self.current_session_id = turn["chat_session_id"]
            if turn.get("transcript"):
                self._messages.append(
                    {"role": "user", "content": f"[Voice] {turn['transcript']}"}
                )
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
            self.session_meta_label.setText(
                f"Voice turn completed · lang={self.last_response_language}"
            )

        def _on_error(error: Exception) -> None:
            self.session_meta_label.setText(previous_meta)
            self.on_error(str(error))

        def _on_cancelled() -> None:
            self.session_meta_label.setText("Voice capture cancelled")

        def _on_finally() -> None:
            if handle_ref and self._voice_handle is handle_ref[0]:
                self._voice_handle = None
                self._set_composer_busy(False)

        handle = self.task_runner.submit(
            _voice_worker,
            label="Listening for voice input...",
            key="chat_voice_listen",
            on_success=_on_success,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._voice_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            if (
                handle.error is None
                and not handle.was_cancelled
                and isinstance(handle.result, tuple)
            ):
                return handle.result[1]
            return None
        return handle

    def speak_last_reply(self, *, wait: bool = False) -> dict | TaskHandle | None:
        if not self.last_assistant_message:
            self.on_error("No LEON response to speak yet.")
            return None

        text = self.last_assistant_message
        lang = self.last_response_language or "auto"
        self.speak_reply_btn.setEnabled(False)

        def _on_success(synth: dict[str, Any]) -> None:
            self.session_meta_label.setText(
                f"Voice synthesized ({synth.get('engine')} · {synth.get('language')} · "
                f"{synth.get('duration_seconds', 0):.2f}s)"
            )

        handle = self.task_runner.submit(
            lambda token: self.api.synthesize_speech(
                text,
                language=lang,
                cancel_token=token,
            ),
            label="Synthesizing voice response...",
            key="chat_voice_speak",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.speak_reply_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            if handle.error is None and not handle.was_cancelled:
                return handle.result
            return None
        return handle

    def stop_voice_playback(self, *, wait: bool = False) -> bool | TaskHandle:
        vsid = self.voice_session_id
        if not vsid:
            return False
        self.stop_voice_btn.setEnabled(False)

        handle = self.task_runner.submit(
            lambda token: self.api.stop_voice_playback(vsid, cancel_token=token),
            label="Stopping voice playback...",
            key="chat_voice_stop",
            on_success=lambda _: self.session_meta_label.setText(
                "Voice playback stopped"
            ),
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.stop_voice_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle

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
