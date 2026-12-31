from collections.abc import Callable
import html
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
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
from apps.desktop.workers import AsyncTaskRunner, TaskHandle


class KnowledgeView(QWidget):
    """Knowledge Base & RAG UI: document upload, indexing, Q&A, and source citations."""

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
        self.last_sources: list[dict] = []
        self._active_handle: TaskHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("Knowledge Base & Book Q&A")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Upload local PDF, TXT, or Markdown documents and ask grounded questions with verified sources"
        )
        subtitle.setObjectName("SectionSubtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        # Upload Row
        upload_card = QFrame()
        upload_card.setObjectName("Card")
        up_layout = QHBoxLayout(upload_card)
        up_layout.setContentsMargins(12, 10, 12, 10)
        up_layout.setSpacing(8)

        self.file_path_input = QLineEdit()
        self.file_path_input.setPlaceholderText("Path to .pdf, .txt, or .md document...")
        up_layout.addWidget(self.file_path_input, stretch=1)

        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.clicked.connect(
            lambda _checked=False: self._browse_file()
        )
        up_layout.addWidget(self.browse_btn)

        self.upload_btn = QPushButton("Index Document")
        self.upload_btn.setObjectName("PrimaryButton")
        self.upload_btn.clicked.connect(
            lambda _checked=False: self.ingest_document()
        )
        up_layout.addWidget(self.upload_btn)

        root.addWidget(upload_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, stretch=1)

        # Left: Indexed Documents List
        docs_card = QFrame()
        docs_card.setObjectName("Card")
        docs_layout = QVBoxLayout(docs_card)
        docs_layout.setContentsMargins(12, 12, 12, 12)
        docs_layout.setSpacing(8)

        docs_header = QLabel("Indexed Documents")
        docs_header.setStyleSheet("font-weight: 700; background: transparent;")
        docs_layout.addWidget(docs_header)

        self.docs_list = QListWidget()
        docs_layout.addWidget(self.docs_list)

        doc_actions = QHBoxLayout()
        self.reindex_btn = QPushButton("Re-index")
        self.reindex_btn.clicked.connect(
            lambda _checked=False: self.reindex_selected()
        )
        self.delete_doc_btn = QPushButton("Remove")
        self.delete_doc_btn.setObjectName("DangerButton")
        self.delete_doc_btn.clicked.connect(
            lambda _checked=False: self.delete_selected()
        )
        doc_actions.addWidget(self.reindex_btn)
        doc_actions.addWidget(self.delete_doc_btn)
        docs_layout.addLayout(doc_actions)
        splitter.addWidget(docs_card)

        # Right: Ask & Source Citations
        qa_card = QFrame()
        qa_card.setObjectName("Card")
        qa_layout = QVBoxLayout(qa_card)
        qa_layout.setContentsMargins(12, 12, 12, 12)
        qa_layout.setSpacing(10)

        ask_row = QHBoxLayout()
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText(
            "Ask a question about your indexed documents..."
        )
        self.query_input.returnPressed.connect(lambda: self.ask_question())
        ask_row.addWidget(self.query_input, stretch=1)

        self.search_btn = QPushButton("Search")
        self.search_btn.clicked.connect(
            lambda _checked=False: self.search_documents()
        )
        ask_row.addWidget(self.search_btn)

        self.ask_btn = QPushButton("Ask LEON")
        self.ask_btn.setObjectName("PrimaryButton")
        self.ask_btn.clicked.connect(
            lambda _checked=False: self.ask_question()
        )
        ask_row.addWidget(self.ask_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(
            lambda _checked=False: self.cancel_active_request()
        )
        ask_row.addWidget(self.cancel_btn)
        qa_layout.addLayout(ask_row)

        self.answer_view = QTextBrowser()
        self.answer_view.setMinimumHeight(140)
        qa_layout.addWidget(self.answer_view, stretch=1)

        sources_label = QLabel("Verified Sources & Page Citations")
        sources_label.setStyleSheet("font-weight: 700; background: transparent;")
        qa_layout.addWidget(sources_label)

        self.sources_list = QListWidget()
        qa_layout.addWidget(self.sources_list, stretch=1)

        splitter.addWidget(qa_card)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

    def _set_busy(self, busy: bool) -> None:
        self.upload_btn.setEnabled(not busy)
        self.reindex_btn.setEnabled(not busy)
        self.delete_doc_btn.setEnabled(not busy)
        self.search_btn.setEnabled(not busy)
        self.ask_btn.setEnabled(not busy)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)

    def cancel_active_request(self) -> bool:
        if self._active_handle is not None and not self._active_handle.is_done:
            return self.task_runner.cancel_handle(self._active_handle)
        return False

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Document to Index",
            "",
            "Documents (*.pdf *.txt *.md *.markdown);;All Files (*)",
        )
        if path:
            self.file_path_input.setText(path)

    def refresh(self, *, wait: bool = False) -> TaskHandle:
        def _on_success(data: dict[str, Any]) -> None:
            self.docs_list.clear()
            for doc in data.get("documents", []):
                pages = f" · {doc['page_count']}p" if doc.get("page_count") else ""
                label = (
                    f"{doc['filename']} ({doc['file_type']}{pages} · "
                    f"{doc['chunk_count']} chunks)"
                )
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, doc["doc_id"])
                self.docs_list.addItem(item)

        handle = self.task_runner.submit(
            lambda token: self.api.list_documents(cancel_token=token),
            label="Loading indexed documents...",
            key="kb_list",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
        )
        if wait:
            self.task_runner.wait_for_handle(handle)
        return handle

    def ingest_document(
        self,
        file_path: str | None = None,
        *,
        reindex: bool = False,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        path = (
            file_path if file_path is not None else self.file_path_input.text()
        ).strip()
        if not path:
            self.on_error("Please choose a file path to index.")
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(result: dict[str, Any]) -> None:
            self.file_path_input.clear()
            doc = result["document"]
            self.answer_view.setHtml(
                f"<p><b>Indexed:</b> {html.escape(doc['filename'])} "
                f"({result['chunks_indexed']} chunks).</p>"
            )
            self.refresh()

        def _on_cancelled() -> None:
            self.answer_view.setHtml("<p><i>Document indexing cancelled.</i></p>")

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.ingest_document(
                path,
                reindex=reindex,
                cancel_token=token,
            ),
            label="Indexing document into Knowledge Base...",
            key="kb_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_cancelled=_on_cancelled,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def _selected_doc_id(self) -> str | None:
        item = self.docs_list.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def reindex_selected(self, *, wait: bool = False) -> dict | TaskHandle | None:
        doc_id = self._selected_doc_id()
        if not doc_id:
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.reindex_document(doc_id, cancel_token=token),
            label="Re-indexing document...",
            key="kb_op",
            on_success=lambda _: self.refresh(),
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def delete_selected(self, *, wait: bool = False) -> bool | TaskHandle:
        doc_id = self._selected_doc_id()
        if not doc_id:
            return False

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.delete_document(doc_id, cancel_token=token),
            label="Removing document from Knowledge Base...",
            key="kb_op",
            on_success=lambda _: self.refresh(),
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.error is None and not handle.was_cancelled
        return handle

    def search_documents(
        self,
        query_override: str | None = None,
        *,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        query = (
            query_override if query_override is not None else self.query_input.text()
        ).strip()
        if not query:
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(res: dict[str, Any]) -> None:
            sources = res.get("results", [])
            self._render_sources(sources)
            self.answer_view.setHtml(
                f"<p><b>Search matches:</b> {len(sources)} relevant fragment(s) found.</p>"
            )

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.search_knowledge(query, cancel_token=token),
            label="Searching Knowledge Base...",
            key="kb_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def ask_question(
        self,
        query_override: str | None = None,
        *,
        wait: bool = False,
    ) -> dict | TaskHandle | None:
        query = (
            query_override if query_override is not None else self.query_input.text()
        ).strip()
        if not query:
            return None

        self._set_busy(True)
        handle_ref: list[TaskHandle] = []

        def _on_success(res: dict[str, Any]) -> None:
            grounded_badge = (
                "Grounded Answer" if res.get("grounded") else "No Matching Sources"
            )
            escaped = html.escape(res.get("answer", "")).replace("\n", "<br/>")
            self.answer_view.setHtml(
                f"<div style='padding:6px;'><b>{grounded_badge}</b><br/><br/>{escaped}</div>"
            )
            self._render_sources(res.get("sources", []))

        def _on_cancelled() -> None:
            self.answer_view.setHtml("<p><i>Knowledge query cancelled.</i></p>")

        def _on_finally() -> None:
            if handle_ref and self._active_handle is handle_ref[0]:
                self._active_handle = None
                self._set_busy(False)

        handle = self.task_runner.submit(
            lambda token: self.api.ask_knowledge(query, cancel_token=token),
            label="Generating grounded answer from Knowledge Base...",
            key="kb_op",
            on_success=_on_success,
            on_error=lambda err: self.on_error(str(err)),
            on_cancelled=_on_cancelled,
            on_finally=_on_finally,
        )
        handle_ref.append(handle)
        self._active_handle = handle

        if wait:
            self.task_runner.wait_for_handle(handle)
            return handle.result if handle.error is None and not handle.was_cancelled else None
        return handle

    def _render_sources(self, sources: list[dict]) -> None:
        self.last_sources = list(sources)
        self.sources_list.clear()
        for src in sources:
            loc = src.get("filename", "unknown")
            if src.get("page_number") is not None:
                loc += f" · Page {src['page_number']}"
            if src.get("section_title"):
                loc += f" · {src['section_title']}"
            text = (
                f"[{src.get('citation_id')}] {loc} (score {src.get('score', 0):.2f})\n"
                f"    {src.get('excerpt', '')[:160]}"
            )
            self.sources_list.addItem(QListWidgetItem(text))
