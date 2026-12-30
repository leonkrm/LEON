import hashlib
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from modules.knowledge.exceptions import (
    CorruptedDocumentError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from modules.knowledge.interfaces import DocumentLoader
from modules.knowledge.models import ExtractedPage, LoadedDocument


DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
_MARKDOWN_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _compute_sha256_and_size(path: Path, *, max_file_size_bytes: int) -> tuple[str, int]:
    if not path.exists() or not path.is_file():
        raise CorruptedDocumentError(f"Document file does not exist: {path}")

    size = path.stat().st_size
    if size > max_file_size_bytes:
        raise FileTooLargeError(
            f"File '{path.name}' ({size} bytes) exceeds limit "
            f"({max_file_size_bytes} bytes)"
        )
    if size == 0:
        raise EmptyDocumentError(f"File '{path.name}' is empty")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest(), size


def _decode_text_bytes(raw: bytes, *, filename: str) -> str:
    if b"\x00" in raw:
        raise CorruptedDocumentError(
            f"File '{filename}' contains binary null bytes and is not valid text"
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise CorruptedDocumentError(
        f"Could not decode text file '{filename}' as UTF-8 or CP1251"
    )


class TextDocumentLoader:
    """Loader for plain text (.txt) files."""

    def __init__(self, *, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".txt"})

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path) -> LoadedDocument:
        content_hash, size = _compute_sha256_and_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
        )
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise CorruptedDocumentError(
                f"Failed to read file '{path.name}': {error}"
            ) from error

        text = _decode_text_bytes(raw, filename=path.name).replace("\r\n", "\n")
        if not text.strip():
            raise EmptyDocumentError(
                f"Text file '{path.name}' contains no readable text"
            )

        return LoadedDocument(
            filename=path.name,
            source_path=str(path.resolve()),
            file_type="txt",
            file_size_bytes=size,
            content_hash=content_hash,
            pages=(ExtractedPage(page_number=None, text=text.strip()),),
            page_count=None,
            title=path.stem,
        )


class MarkdownDocumentLoader:
    """Loader for Markdown (.md, .markdown) files preserving heading sections."""

    def __init__(self, *, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".md", ".markdown"})

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path) -> LoadedDocument:
        content_hash, size = _compute_sha256_and_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
        )
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise CorruptedDocumentError(
                f"Failed to read file '{path.name}': {error}"
            ) from error

        text = _decode_text_bytes(raw, filename=path.name).replace("\r\n", "\n")
        if not text.strip():
            raise EmptyDocumentError(
                f"Markdown file '{path.name}' contains no readable text"
            )

        sections: list[ExtractedPage] = []
        current_heading: str | None = None
        document_title: str | None = None
        buffer: list[str] = []

        for line in text.splitlines():
            match = _MARKDOWN_HEADING_PATTERN.match(line.strip())
            if match is not None:
                if buffer and "\n".join(buffer).strip():
                    sections.append(
                        ExtractedPage(
                            page_number=None,
                            text="\n".join(buffer).strip(),
                            section_title=current_heading,
                        )
                    )
                    buffer.clear()

                heading_text = match.group(2).strip()
                if document_title is None and len(match.group(1)) == 1:
                    document_title = heading_text
                current_heading = heading_text
                buffer.append(heading_text)
            else:
                buffer.append(line)

        if buffer and "\n".join(buffer).strip():
            sections.append(
                ExtractedPage(
                    page_number=None,
                    text="\n".join(buffer).strip(),
                    section_title=current_heading,
                )
            )

        if not sections:
            raise EmptyDocumentError(
                f"Markdown file '{path.name}' contains no readable text"
            )

        return LoadedDocument(
            filename=path.name,
            source_path=str(path.resolve()),
            file_type="md",
            file_size_bytes=size,
            content_hash=content_hash,
            pages=tuple(sections),
            page_count=None,
            title=document_title or path.stem,
        )


class PDFDocumentLoader:
    """Loader for PDF (.pdf) documents preserving 1-based page numbers."""

    def __init__(self, *, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf"})

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path) -> LoadedDocument:
        content_hash, size = _compute_sha256_and_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
        )

        try:
            with path.open("rb") as handle:
                header = handle.read(8)
        except OSError as error:
            raise CorruptedDocumentError(
                f"Failed to open PDF '{path.name}': {error}"
            ) from error

        if not header.startswith(b"%PDF-"):
            raise CorruptedDocumentError(
                f"File '{path.name}' does not have a valid PDF header"
            )

        try:
            reader = PdfReader(str(path), strict=False)
            if reader.is_encrypted:
                raise CorruptedDocumentError(
                    f"PDF '{path.name}' is encrypted and cannot be read without a password"
                )
            total_pages = len(reader.pages)
        except CorruptedDocumentError:
            raise
        except (PdfReadError, OSError, ValueError, KeyError, TypeError) as error:
            raise CorruptedDocumentError(
                f"PDF '{path.name}' is corrupted or unreadable: {error}"
            ) from error

        if total_pages == 0:
            raise EmptyDocumentError(f"PDF '{path.name}' contains 0 pages")

        pages: list[ExtractedPage] = []
        warnings: list[str] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception as error:
                warnings.append(
                    f"Page {page_idx}: text extraction failed ({type(error).__name__})"
                )
                continue

            cleaned = raw_text.replace("\r\n", "\n").strip()
            if not cleaned:
                warnings.append(
                    f"Page {page_idx}: no extractable text (possibly scanned/image-only)"
                )
                continue

            pages.append(
                ExtractedPage(
                    page_number=page_idx,
                    text=cleaned,
                )
            )

        if not pages:
            raise EmptyDocumentError(
                f"PDF '{path.name}' contains no extractable text across {total_pages} page(s)"
            )

        pdf_title: str | None = None
        try:
            meta = reader.metadata
            if meta and getattr(meta, "title", None):
                candidate = str(meta.title).strip()
                if candidate:
                    pdf_title = candidate
        except Exception:
            pdf_title = None

        return LoadedDocument(
            filename=path.name,
            source_path=str(path.resolve()),
            file_type="pdf",
            file_size_bytes=size,
            content_hash=content_hash,
            pages=tuple(pages),
            page_count=total_pages,
            title=pdf_title or path.stem,
            warnings=tuple(warnings),
        )


class CompositeDocumentLoader:
    """Extensible registry dispatching file loading by extension (PDF, TXT, MD, future DOCX)."""

    def __init__(
        self,
        loaders: list[DocumentLoader] | None = None,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        self._loaders: dict[str, DocumentLoader] = {}
        default_loaders: list[DocumentLoader] = loaders or [
            PDFDocumentLoader(max_file_size_bytes=max_file_size_bytes),
            TextDocumentLoader(max_file_size_bytes=max_file_size_bytes),
            MarkdownDocumentLoader(max_file_size_bytes=max_file_size_bytes),
        ]
        for loader in default_loaders:
            self.register_loader(loader)

    def register_loader(self, loader: DocumentLoader) -> None:
        for ext in loader.supported_extensions:
            normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self._loaders[normalized] = loader

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._loaders.keys())

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self._loaders

    def load(self, path: Path) -> LoadedDocument:
        ext = path.suffix.lower()
        loader = self._loaders.get(ext)
        if loader is None:
            supported = ", ".join(sorted(self._loaders.keys()))
            raise UnsupportedFileTypeError(
                f"Unsupported file format '{ext or '<none>'}'. Supported: {supported}"
            )
        return loader.load(path)
