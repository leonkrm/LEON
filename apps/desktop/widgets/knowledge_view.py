from collections.abc import Callable
import html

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

from apps.desktop.api_client import LeonAPIClient, LeonAPIError


class KnowledgeView(QWidget):
    """Knowledge Base & RAG UI: document upload, indexing, Q&A, and source citations."""

    def __init__(
        self,
        api_client: LeonAPIClient,
        *,
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__()
        self.api = api_client
        self.on_error = on_error
        self.last_sources: list[dict] = []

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
        self.query_input.setPlaceholderText("Ask a question about your indexed documents...")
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

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Document to Index",
            "",
            "Documents (*.pdf *.txt *.md *.markdown);;All Files (*)",
        )
        if path:
            self.file_path_input.setText(path)

    def refresh(self) -> None:
        try:
            data = self.api.list_documents()
        except LeonAPIError as error:
            self.on_error(str(error))
            return

        self.docs_list.clear()
        for doc in data.get("documents", []):
            pages = f" · {doc['page_count']}p" if doc.get("page_count") else ""
            label = f"{doc['filename']} ({doc['file_type']}{pages} · {doc['chunk_count']} chunks)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, doc["doc_id"])
            self.docs_list.addItem(item)

    def ingest_document(self, file_path: str | None = None, *, reindex: bool = False) -> dict | None:
        path = (file_path if file_path is not None else self.file_path_input.text()).strip()
        if not path:
            self.on_error("Please choose a file path to index.")
            return None

        try:
            result = self.api.ingest_document(path, reindex=reindex)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        self.file_path_input.clear()
        self.refresh()
        doc = result["document"]
        self.answer_view.setHtml(
            f"<p><b>Indexed:</b> {html.escape(doc['filename'])} "
            f"({result['chunks_indexed']} chunks).</p>"
        )
        return result

    def _selected_doc_id(self) -> str | None:
        item = self.docs_list.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def reindex_selected(self) -> dict | None:
        doc_id = self._selected_doc_id()
        if not doc_id:
            return None
        try:
            res = self.api.reindex_document(doc_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None
        self.refresh()
        return res

    def delete_selected(self) -> bool:
        doc_id = self._selected_doc_id()
        if not doc_id:
            return False
        try:
            self.api.delete_document(doc_id)
        except LeonAPIError as error:
            self.on_error(str(error))
            return False
        self.refresh()
        return True

    def search_documents(self, query_override: str | None = None) -> dict | None:
        query = (query_override if query_override is not None else self.query_input.text()).strip()
        if not query:
            return None
        try:
            res = self.api.search_knowledge(query)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        sources = res.get("results", [])
        self._render_sources(sources)
        self.answer_view.setHtml(
            f"<p><b>Search matches:</b> {len(sources)} relevant fragment(s) found.</p>"
        )
        return res

    def ask_question(self, query_override: str | None = None) -> dict | None:
        query = (query_override if query_override is not None else self.query_input.text()).strip()
        if not query:
            return None
        try:
            res = self.api.ask_knowledge(query)
        except LeonAPIError as error:
            self.on_error(str(error))
            return None

        grounded_badge = (
            "Grounded Answer" if res.get("grounded") else "No Matching Sources"
        )
        escaped = html.escape(res.get("answer", "")).replace("\n", "<br/>")
        self.answer_view.setHtml(
            f"<div style='padding:6px;'><b>{grounded_badge}</b><br/><br/>{escaped}</div>"
        )
        self._render_sources(res.get("sources", []))
        return res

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
