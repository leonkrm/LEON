from PySide6.QtCore import QEasingCurve, QPropertyAnimation
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient
from apps.desktop.settings_store import DesktopSettings, DesktopSettingsStore
from apps.desktop.theme import get_stylesheet
from apps.desktop.widgets import (
    AgentsView,
    ChatView,
    HomeView,
    KnowledgeView,
    MemoryView,
    SettingsView,
)
from apps.desktop.workers import AsyncTaskRunner, TaskHandle


class LeonMainWindow(QMainWindow):
    """Main Desktop Window for LEON (Fedora 45 GNOME Wayland)."""

    def __init__(
        self,
        *,
        api_client: LeonAPIClient | None = None,
        settings_store: DesktopSettingsStore | None = None,
        auto_refresh: bool = True,
    ) -> None:
        super().__init__()
        self.settings_store = settings_store or DesktopSettingsStore()
        self.settings: DesktopSettings = self.settings_store.load()
        self.api = api_client or LeonAPIClient(
            base_url=self.settings.api_base_url,
            timeout=self.settings.request_timeout,
        )
        self.task_runner = AsyncTaskRunner(self)
        self.task_runner.busy_changed.connect(self._on_busy_changed)
        self._health_handle: TaskHandle | None = None

        self.setWindowTitle("LEON — Personal AI Companion")
        self.resize(self.settings.window_width, self.settings.window_height)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- Left Navigation Rail ---
        rail = QFrame()
        rail.setObjectName("NavRail")
        rail.setFixedWidth(204)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(14, 20, 14, 16)
        rail_layout.setSpacing(6)

        brand = QLabel("LEON")
        brand.setObjectName("BrandTitle")
        tagline = QLabel("AI Companion · Local-First")
        tagline.setObjectName("BrandSubtitle")
        rail_layout.addWidget(brand)
        rail_layout.addWidget(tagline)
        rail_layout.addSpacing(16)

        self.nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("home", "Home"),
            ("chat", "Chat"),
            ("knowledge", "Knowledge Base"),
            ("agents", "Agents & Tasks"),
            ("memory", "Memory"),
            ("settings", "Settings"),
        ]
        for key, label in nav_items:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setProperty("active", "false")
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate_to(k))
            rail_layout.addWidget(btn)
            self.nav_buttons[key] = btn

        rail_layout.addStretch()

        self.connection_pill = QLabel("Connecting...")
        self.connection_pill.setObjectName("StatusPill")
        self.connection_pill.setWordWrap(True)
        rail_layout.addWidget(self.connection_pill)

        self.reconnect_btn = QPushButton("Reconnect")
        self.reconnect_btn.clicked.connect(
            lambda _checked=False: self.refresh_connection_status()
        )
        rail_layout.addWidget(self.reconnect_btn)

        outer.addWidget(rail)

        # --- Right Main Content Area ---
        content_container = QWidget()
        content_layout = QVBoxLayout(content_container)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Error Banner
        self.error_banner = QFrame()
        self.error_banner.setObjectName("ErrorBanner")
        err_layout = QHBoxLayout(self.error_banner)
        err_layout.setContentsMargins(14, 8, 14, 8)
        self.error_label = QLabel("")
        self.error_label.setObjectName("ErrorBannerText")
        self.error_label.setWordWrap(True)
        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.clicked.connect(self.clear_error)
        err_layout.addWidget(self.error_label, stretch=1)
        err_layout.addWidget(dismiss_btn)
        self.error_banner.setVisible(False)
        content_layout.addWidget(self.error_banner)

        # Global Non-Blocking Activity / Loading Bar
        self.busy_bar = QFrame()
        self.busy_bar.setObjectName("BusyBar")
        busy_layout = QHBoxLayout(self.busy_bar)
        busy_layout.setContentsMargins(14, 6, 14, 6)
        busy_layout.setSpacing(10)

        self.busy_progress = QProgressBar()
        self.busy_progress.setRange(0, 0)
        self.busy_progress.setFixedWidth(110)
        self.busy_progress.setTextVisible(False)
        busy_layout.addWidget(self.busy_progress)

        self.busy_label = QLabel("Working...")
        self.busy_label.setObjectName("BusyLabel")
        busy_layout.addWidget(self.busy_label, stretch=1)

        self.cancel_active_btn = QPushButton("Cancel")
        self.cancel_active_btn.setObjectName("DangerButton")
        self.cancel_active_btn.clicked.connect(
            lambda _checked=False: self.task_runner.cancel_all()
        )
        busy_layout.addWidget(self.cancel_active_btn)
        self.busy_bar.setVisible(False)
        content_layout.addWidget(self.busy_bar)

        # Stacked Views
        self.stack = QStackedWidget()
        self.home_view = HomeView(
            self.api,
            on_navigate=self.navigate_to,
            on_error=self.show_error,
            task_runner=self.task_runner,
        )
        self.chat_view = ChatView(
            self.api,
            on_error=self.show_error,
            on_session_changed=self._on_chat_session_changed,
            task_runner=self.task_runner,
        )
        self.chat_view.auto_speak_enabled = self.settings.auto_speak_responses
        self.chat_view.require_wake_word = self.settings.require_wake_word

        self.knowledge_view = KnowledgeView(
            self.api,
            on_error=self.show_error,
            task_runner=self.task_runner,
        )
        self.agents_view = AgentsView(
            self.api,
            on_error=self.show_error,
            task_runner=self.task_runner,
        )
        self.memory_view = MemoryView(
            self.api,
            on_error=self.show_error,
            task_runner=self.task_runner,
        )
        self.settings_view = SettingsView(
            self.api,
            self.settings,
            on_theme_changed=self.apply_theme,
            on_settings_saved=self._on_settings_saved,
            on_error=self.show_error,
            on_model_changed=self.refresh_connection_status,
            task_runner=self.task_runner,
        )

        self.views: dict[str, QWidget] = {
            "home": self.home_view,
            "chat": self.chat_view,
            "knowledge": self.knowledge_view,
            "agents": self.agents_view,
            "memory": self.memory_view,
            "settings": self.settings_view,
        }
        for widget in self.views.values():
            self.stack.addWidget(widget)

        self._fade_effect = QGraphicsOpacityEffect(self.stack)
        self.stack.setGraphicsEffect(self._fade_effect)
        self._fade_anim = QPropertyAnimation(self._fade_effect, b"opacity", self)
        self._fade_anim.setDuration(140)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        content_layout.addWidget(self.stack, stretch=1)
        outer.addWidget(content_container, stretch=1)

        self.current_page = "home"
        self.apply_theme(self.settings.theme)
        self.navigate_to("home", animate=False, refresh=auto_refresh)

        if auto_refresh:
            self.refresh_connection_status()

    def _on_busy_changed(self, is_busy: bool, label: str) -> None:
        self.busy_label.setText(label or "Working...")
        self.busy_bar.setVisible(is_busy)

    def wait_for_tasks(self, *, timeout_ms: int = 10000) -> bool:
        """Wait for all active background Qt tasks while pumping UI events."""
        return self.task_runner.wait_for_all(timeout_ms=timeout_ms)

    def apply_theme(self, theme: str) -> None:
        self.settings.theme = theme
        self.setStyleSheet(get_stylesheet(theme))

    def show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_banner.setVisible(True)

    def clear_error(self) -> None:
        self.error_label.setText("")
        self.error_banner.setVisible(False)

    def refresh_connection_status(self, *, wait: bool = False) -> bool | TaskHandle:
        self.connection_pill.setText("Connecting...")
        self.connection_pill.setProperty("status", "warn")
        self._repolish(self.connection_pill)
        self.reconnect_btn.setEnabled(False)

        handle_ref: list[TaskHandle] = []

        def _on_success(health: dict) -> None:
            self.clear_error()
            provider = health.get("provider", "model")
            model = health.get("model", "unknown")
            status = health.get("provider_status", "unavailable")
            self.connection_pill.setText(f"{model}\n{provider} · {status}")
            self.connection_pill.setProperty(
                "status",
                "ok" if status == "connected" else "warn",
            )
            self._repolish(self.connection_pill)

        def _on_error(error: Exception) -> None:
            self.connection_pill.setText("Core Offline")
            self.connection_pill.setProperty("status", "error")
            self._repolish(self.connection_pill)
            self.show_error(str(error))

        def _on_cancelled() -> None:
            self.connection_pill.setText("Connection check cancelled")
            self.connection_pill.setProperty("status", "warn")
            self._repolish(self.connection_pill)

        def _on_finally() -> None:
            if handle_ref and self._health_handle is handle_ref[0]:
                self._health_handle = None
                self.reconnect_btn.setEnabled(True)

        handle = self.task_runner.submit(
            lambda token: self.api.get_health(cancel_token=token),
            label="Checking LEON Core connection...",
            key="core_health",
            on_success=_on_success,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._health_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle

    def navigate_to(
        self,
        page_key: str,
        *,
        animate: bool = True,
        refresh: bool = True,
    ) -> None:
        if page_key not in self.views:
            return
        self.current_page = page_key
        target_widget = self.views[page_key]
        self.stack.setCurrentWidget(target_widget)

        for key, btn in self.nav_buttons.items():
            btn.setProperty("active", "true" if key == page_key else "false")
            self._repolish(btn)

        if animate:
            self._fade_anim.stop()
            self._fade_anim.setStartValue(0.85)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()

        if not refresh:
            return

        if page_key == "home":
            self.home_view.refresh()
        elif page_key == "chat":
            self.chat_view.refresh_models()
            self.chat_view.refresh_sessions(
                select_session_id=self.chat_view.current_session_id
                or self.settings.last_session_id
            )
        elif page_key == "knowledge":
            self.knowledge_view.refresh()
        elif page_key == "agents":
            self.agents_view.refresh()
        elif page_key == "memory":
            self.memory_view.refresh()
        elif page_key == "settings":
            self.settings_view.refresh()

    def _on_chat_session_changed(self, session_id: str | None) -> None:
        self.settings.last_session_id = session_id

    def _on_settings_saved(self, settings: DesktopSettings) -> None:
        self.settings = settings
        self.chat_view.auto_speak_enabled = settings.auto_speak_responses
        self.chat_view.require_wake_word = settings.require_wake_word
        try:
            self.api.set_base_url(settings.api_base_url)
        except ValueError as error:
            self.show_error(str(error))
        self.settings_store.save(settings)
        self.refresh_connection_status()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.task_runner.shutdown(timeout_ms=3000)
        self.settings.window_width = self.width()
        self.settings.window_height = self.height()
        self.settings.last_session_id = self.chat_view.current_session_id
        self.settings_store.save(self.settings)
        self.api.close()
        super().closeEvent(event)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
