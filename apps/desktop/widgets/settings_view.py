from collections.abc import Callable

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

from apps.desktop.api_client import LeonAPIClient, LeonAPIError
from apps.desktop.settings_store import DesktopSettings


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
        on_model_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.api = api_client
        self.settings = settings
        self.on_theme_changed = on_theme_changed
        self.on_settings_saved = on_settings_saved
        self.on_error = on_error
        self.on_model_changed = on_model_changed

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

        self.wake_word_checkbox = QCheckBox("Require wake word 'Леон' in voice sessions")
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

    def refresh(self) -> None:
        try:
            models = self.api.get_models()
            active = models.get("active_model", "qwen3:8b")
            choices: list[str] = []
            for prov_name, prov in models.get("providers", {}).items():
                if not prov.get("enabled", True):
                    continue
                for m in prov.get("models", []):
                    label = m if prov_name == models.get("active_provider") else f"{prov_name}/{m}"
                    if label not in choices:
                        choices.append(label)
            if active not in choices:
                choices.insert(0, active)
            self.model_combo.clear()
            self.model_combo.addItems(choices)
            self.model_combo.setCurrentText(active)
        except LeonAPIError:
            pass

        try:
            pref = self.api.get_user_language()
            self.language_combo.setCurrentText(pref.get("language", "auto"))
        except LeonAPIError:
            pass

    def test_connection(self) -> bool:
        try:
            self.api.set_base_url(self.api_url_input.text())
            health = self.api.get_health()
        except (LeonAPIError, ValueError) as error:
            self.status_label.setText(f"Connection failed: {error}")
            self.on_error(str(error))
            return False

        self.status_label.setText(
            f"Connected · {health.get('provider')}/{health.get('model')} ({health.get('provider_status')})"
        )
        return True

    def apply_active_model(self, model_override: str | None = None) -> dict | None:
        target = (
            model_override if model_override is not None else self.model_combo.currentText()
        ).strip()
        if not target:
            return None
        try:
            res = self.api.set_active_model(target)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self.status_label.setText(
            f"Active model set to {res['active_provider']}/{res['active_model']}"
        )
        if self.on_model_changed:
            self.on_model_changed()
        return res

    def apply_user_language(self, language_override: str | None = None) -> dict | None:
        target = (
            language_override
            if language_override is not None
            else self.language_combo.currentText()
        ).strip()
        try:
            res = self.api.set_user_language(target)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self.status_label.setText(f"Global language preference saved: {res['language']}")
        return res

    def save_desktop_settings(self) -> DesktopSettings:
        self.settings.theme = self.theme_combo.currentText()
        self.settings.api_base_url = self.api_url_input.text().strip().rstrip("/")
        self.settings.auto_speak_responses = self.auto_speak_checkbox.isChecked()
        self.settings.require_wake_word = self.wake_word_checkbox.isChecked()
        self.on_settings_saved(self.settings)
        self.status_label.setText("Desktop settings saved")
        return self.settings
