from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.api_client import LeonAPIClient, LeonAPIError


class MemoryView(QWidget):
    """User-controlled Persistent Memory console backed strictly by LEON Core API."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("Persistent Memory Control")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Inspect, search, add, or delete long-term memories and control memory consent"
        )
        subtitle.setObjectName("SectionSubtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        # Consent Card
        consent_card = QFrame()
        consent_card.setObjectName("Card")
        c_layout = QHBoxLayout(consent_card)
        c_layout.setContentsMargins(14, 10, 14, 10)
        c_layout.setSpacing(16)

        self.allow_lt_checkbox = QCheckBox("Allow Long-term Memory")
        self.allow_auto_checkbox = QCheckBox("Allow Auto-Extraction")
        self.require_confirm_checkbox = QCheckBox("Require Explicit Confirmation")

        self.save_consent_btn = QPushButton("Save Consent")
        self.save_consent_btn.clicked.connect(
            lambda _checked=False: self.save_consent()
        )

        c_layout.addWidget(self.allow_lt_checkbox)
        c_layout.addWidget(self.allow_auto_checkbox)
        c_layout.addWidget(self.require_confirm_checkbox)
        c_layout.addStretch()
        c_layout.addWidget(self.save_consent_btn)
        root.addWidget(consent_card)

        # Add Memory Row
        add_card = QFrame()
        add_card.setObjectName("Card")
        add_layout = QHBoxLayout(add_card)
        add_layout.setContentsMargins(12, 10, 12, 10)
        add_layout.setSpacing(8)

        self.category_combo = QComboBox()
        self.category_combo.addItems(["note", "fact", "preference", "project", "goal"])
        add_layout.addWidget(self.category_combo)

        self.importance_spin = QSpinBox()
        self.importance_spin.setRange(1, 5)
        self.importance_spin.setValue(3)
        add_layout.addWidget(self.importance_spin)

        self.memory_input = QLineEdit()
        self.memory_input.setPlaceholderText("Add a confirmed long-term memory...")
        self.memory_input.returnPressed.connect(lambda: self.add_memory())
        add_layout.addWidget(self.memory_input, stretch=1)

        self.add_memory_btn = QPushButton("Save Memory")
        self.add_memory_btn.setObjectName("PrimaryButton")
        self.add_memory_btn.clicked.connect(
            lambda _checked=False: self.add_memory()
        )
        add_layout.addWidget(self.add_memory_btn)
        root.addWidget(add_card)

        # Search & List
        search_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search memories...")
        self.search_input.returnPressed.connect(self.refresh_entries)
        search_row.addWidget(self.search_input, stretch=1)

        self.search_btn = QPushButton("Search")
        self.search_btn.clicked.connect(
            lambda _checked=False: self.refresh_entries()
        )
        search_row.addWidget(self.search_btn)

        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.setObjectName("DangerButton")
        self.delete_btn.clicked.connect(
            lambda _checked=False: self.delete_selected()
        )
        search_row.addWidget(self.delete_btn)
        root.addLayout(search_row)

        self.entries_list = QListWidget()
        root.addWidget(self.entries_list, stretch=1)

    def refresh(self) -> None:
        try:
            consent = self.api.get_memory_consent()
            self.allow_lt_checkbox.setChecked(bool(consent.get("allow_long_term_memory", True)))
            self.allow_auto_checkbox.setChecked(bool(consent.get("allow_auto_extraction", False)))
            self.require_confirm_checkbox.setChecked(
                bool(consent.get("require_explicit_confirmation", True))
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return

        self.refresh_entries()

    def refresh_entries(self) -> None:
        query = self.search_input.text().strip() or None
        try:
            data = self.api.list_memories(query=query)
        except LeonAPIError as error:
            self.on_error(str(error))
            return

        self.entries_list.clear()
        for entry in data.get("entries", []):
            label = (
                f"[{entry['category']} · ★{entry['importance']}] {entry['content']}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry["memory_id"])
            self.entries_list.addItem(item)

    def save_consent(self) -> dict | None:
        try:
            res = self.api.update_memory_consent(
                allow_long_term_memory=self.allow_lt_checkbox.isChecked(),
                allow_auto_extraction=self.allow_auto_checkbox.isChecked(),
                require_explicit_confirmation=self.require_confirm_checkbox.isChecked(),
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        return res

    def add_memory(self, text_override: str | None = None) -> dict | None:
        content = (
            text_override if text_override is not None else self.memory_input.text()
        ).strip()
        if not content:
            return None
        try:
            created = self.api.create_memory(
                content,
                category=self.category_combo.currentText(),
                importance=self.importance_spin.value(),
            )
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        self.memory_input.clear()
        self.refresh_entries()
        return created

    def delete_selected(self) -> bool:
        item = self.entries_list.currentItem()
        if item is None:
            return False
        mem_id = item.data(Qt.ItemDataRole.UserRole)
        try:
            self.api.delete_memory(mem_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return False
        self.refresh_entries()
        return True
