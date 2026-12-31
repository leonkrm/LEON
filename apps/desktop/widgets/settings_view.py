from collections.abc import Callable
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import (
    LeonAPIClient,
    LeonAPIError,
    LeonRequestCancelledError,
)
from apps.desktop.settings_store import DesktopSettings
from apps.desktop.workers import AsyncTaskRunner, CancellationToken, TaskHandle


class SettingsView(QWidget):
    """System, Theme, Connection, Model, Language, and Voice Settings."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        settings: DesktopSettings,
        *,
        on_theme_changed: Callable[[str], None],
        on_settings_saved: Callable[[DesktopSettings], None],
        on_error: Callable[[str], None],
        on_model_changed: Callable[[], Any] | None = None,
        task_runner: AsyncTaskRunner | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.settings = settings
        self.on_theme_changed = on_theme_changed
        self.on_settings_saved = on_settings_saved
        self.on_error = on_error
        self.on_model_changed = on_model_changed
        self.task_runner = task_runner or AsyncTaskRunner(self)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("System & Preferences")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Configure theme, LEON Core connection, default model, global language, and voice behavior"
        )
        subtitle.setObjectName("SectionSubtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(12)

        # Theme
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        self.theme_combo.setCurrentText(settings.theme)
        self.theme_combo.currentTextChanged.connect(self._handle_theme_change)
        form.addRow("Appearance Theme:", self.theme_combo)

        # API URL
        url_row = QHBoxLayout()
        self.api_url_input = QLineEdit(settings.api_base_url)
        url_row.addWidget(self.api_url_input, stretch=1)
        self.test_conn_btn = QPushButton("Test Connection")
        self.test_conn_btn.clicked.connect(
            lambda _checked=False: self.test_connection()
        )
        url_row.addWidget(self.test_conn_btn)
        form.addRow("LEON Core API URL:", url_row)

        # Default Model
        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItem("qwen3:8b")
        model_row.addWidget(self.model_combo, stretch=1)
        self.apply_model_btn = QPushButton("Set Active Model")
        self.apply_model_btn.clicked.connect(
            lambda _checked=False: self.apply_active_model()
        )
        model_row.addWidget(self.apply_model_btn)
        form.addRow("Active AI Model:", model_row)

        # Global Language Preference
        lang_row = QHBoxLayout()
        self.language_combo = QComboBox()
        self.language_combo.addItems(["auto", "ru", "kk", "en", "ko", "zh"])
        lang_row.addWidget(self.language_combo, stretch=1)
        self.apply_lang_btn = QPushButton("Save Language")
        self.apply_lang_btn.clicked.connect(
            lambda _checked=False: self.apply_user_language()
        )
        lang_row.addWidget(self.apply_lang_btn)
        form.addRow("Global Preferred Language:", lang_row)

        # Voice Toggles
        self.auto_speak_checkbox = QCheckBox("Automatically speak LEON chat replies")
        self.auto_speak_checkbox.setChecked(settings.auto_speak_responses)
        form.addRow("Voice Output:", self.auto_speak_checkbox)

        self.wake_word_checkbox = QCheckBox(
            "Require wake word 'Леон' in voice sessions"
        )
        self.wake_word_checkbox.setChecked(settings.require_wake_word)
        form.addRow("Wake Word:", self.wake_word_checkbox)

        # Save Button & Status
        action_row = QHBoxLayout()
        self.save_btn = QPushButton("Save Desktop Settings")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(
            lambda _checked=False: self.save_desktop_settings()
        )
        action_row.addWidget(self.save_btn)

        self.status_label = QLabel("")
        self.status_label.setObjectName("MutedLabel")
        action_row.addWidget(self.status_label, stretch=1)
        form.addRow("", action_row)

        root.addWidget(card)
        root.addStretch()

    def _handle_theme_change(self, theme: str) -> None:
        self.settings.theme = theme
        self.on_theme_changed(theme)

    def refresh(self, *, wait: bool = False) -> TaskHandle:
        def _fetch(
            token: CancellationToken,
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            models_data: dict[str, Any] | None = None
            pref_data: dict[str, Any] | None = None
            try:
                models_data = self.api.get_models(cancel_token=token)
            except LeonRequestCancelledError:
                raise
            except LeonAPIError:
                models_data = None

            if token.is_cancelled:
                raise LeonRequestCancelledError("Settings refresh cancelled")

            try:
                pref_data = self.api.get_user_language(cancel_token=token)
            except LeonRequestCancelledError:
                raise
            except LeonAPIError:
                pref_data = None

            return models_data, pref_data

        def _on_success(
            payload: tuple[dict[str, Any] | None, dict[str, Any] | None],
        ) -> None:
            models, pref = payload
            if models is not None:
                active = models.get("active_model", "qwen3:8b")
                choices: list[str] = []
                for prov_name, prov in models.get("providers", {}).items():
                    if not prov.get("enabled", True):
                        continue
                    for m in prov.get("models", []):
                        label = (
                            m
                            if prov_name == models.get("active_provider")
                            else f"{prov_name}/{m}"
                        )
                        if label not in choices:
                            choices.append(label)
                if active not in choices:
                    choices.insert(0, active)
                self.model_combo.clear()
                self.model_combo.addItems(choices)
                self.model_combo.setCurrentText(active)

            if pref is not None:
                self.language_combo.setCurrentText(pref.get("language", "auto"))

        handle = self.task_runner.submit(
            _fetch,
            label="Loading system settings...",
            key="settings_refresh",
            on_success=_on_success,
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

    def test_connection(self, *, wait: bool = False) -> bool | TaskHandle:
        try:
            self.api.set_base_url(self.api_url_input.text())
        except ValueError as error:
            self.status_label.setText(f"Connection failed: {error}")
            self.on_error(str(error))
            return False

        self.test_conn_btn.setEnabled(False)
        self.status_label.setText("Testing connection...")

        def _on_success(health: dict[str, Any]) -> None:
            self.status_label.setText(
                f"Connected · {health.get('provider')}/{health.get('model')} "
                f"({health.get('provider_status')})"
            )

        def _on_error(error: Exception) -> None:
            self.status_label.setText(f"Connection failed: {error}")
            self.on_error(str(error))

        handle = self.task_runner.submit(
            lambda token: self.api.get_health(cancel_token=token),
            label="Testing LEON Core connection...",
            key="settings_test_connection",
            on_success=_on_success,
            on_error=_on_error,
            on_finally=lambda: self.test_conn_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle

    def apply_active_model(
        self,
        model_override: str | None = None,
        *,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        target = (
            model_override
            if model_override is not None
            else self.model_combo.currentText()
        ).strip()
        if not target:
            return None

        self.apply_model_btn.setEnabled(False)

        def _on_success(res: dict[str, Any]) -> None:
            self.status_label.setText(
                f"Active model set to {res['active_provider']}/{res['active_model']}"
            )
            if self.on_model_changed:
                self.on_model_changed()

        handle = self.task_runner.submit(
            lambda token: self.api.set_active_model(target, cancel_token=token),
            label=f"Switching active model to {target}...",
            key="settings_active_model",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.apply_model_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def apply_user_language(
        self,
        language_override: str | None = None,
        *,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        target = (
            language_override
            if language_override is not None
            else self.language_combo.currentText()
        ).strip()
        if not target:
            return None

        self.apply_lang_btn.setEnabled(False)

        def _on_success(res: dict[str, Any]) -> None:
            self.status_label.setText(
                f"Global language preference saved: {res['language']}"
            )

        handle = self.task_runner.submit(
            lambda token: self.api.set_user_language(target, cancel_token=token),
            label=f"Saving preferred language ({target})...",
            key="settings_user_language",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=lambda: self.apply_lang_btn.setEnabled(True),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def save_desktop_settings(self) -> DesktopSettings:
        self.settings.theme = self.theme_combo.currentText()
        self.settings.api_base_url = self.api_url_input.text().strip().rstrip("/")
        self.settings.auto_speak_responses = self.auto_speak_checkbox.isChecked()
        self.settings.require_wake_word = self.wake_word_checkbox.isChecked()
        self.on_settings_saved(self.settings)
        self.status_label.setText("Desktop settings saved")
        return self.settings
