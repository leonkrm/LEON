import io
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from modules.knowledge import (
    CompositeDocumentLoader,
    CorruptedDocumentError,
    DocumentLoader,
    EmptyDocumentError,
    ExtractedPage,
    FileTooLargeError,
    LoadedDocument,
    MarkdownDocumentLoader,
    PDFDocumentLoader,
    TextChunker,
    TextDocumentLoader,
    UnsupportedFileTypeError,
)


def build_pdf_bytes(pages: list[str], *, title: str | None = None) -> bytes:
    writer = PdfWriter()
    if title:
        writer.add_metadata({"/Title": title})

    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            font_ref = writer._add_object(font)
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): font_ref}
                    )
                }
            )
            escaped = (
                text.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream = DecodedStreamObject()
            stream.set_data(
                f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
            )
            page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_pdf_loader_with_text_and_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "orbital_mechanics.pdf"
    pdf_path.write_bytes(
        build_pdf_bytes(
            [
                "Page one explains Hohmann transfer orbits between circular paths.",
                "Page two covers delta-v budgets and rocket staging equations.",
            ],
            title="Orbital Mechanics Primer",
        )
    )

    loader = PDFDocumentLoader()
    assert isinstance(loader, DocumentLoader)

    loaded = loader.load(pdf_path)
    assert loaded.file_type == "pdf"
    assert loaded.title == "Orbital Mechanics Primer"
    assert loaded.page_count == 2
    assert len(loaded.pages) == 2
    assert loaded.pages[0].page_number == 1
    assert "Hohmann transfer" in loaded.pages[0].text
    assert loaded.pages[1].page_number == 2
    assert "delta-v" in loaded.pages[1].text
    assert loaded.warnings == ()


def test_pdf_with_problematic_blank_page_and_image_only_pdf(
    tmp_path: Path,
) -> None:
    # Partial extraction: page 2 has no extractable text -> warning recorded, pages 1 & 3 preserved.
    partial_pdf = tmp_path / "partial_scan.pdf"
    partial_pdf.write_bytes(
        build_pdf_bytes(
            [
                "Chapter 1: Introduction to compiler design and lexical analysis.",
                "",
                "Chapter 3: Intermediate representation and optimization passes.",
            ]
        )
    )
    loaded = PDFDocumentLoader().load(partial_pdf)
    assert loaded.page_count == 3
    assert [p.page_number for p in loaded.pages] == [1, 3]
    assert len(loaded.warnings) == 1
    assert "Page 2" in loaded.warnings[0]

    # All pages blank/scanned -> EmptyDocumentError.
    blank_pdf = tmp_path / "scanned_only.pdf"
    blank_pdf.write_bytes(build_pdf_bytes(["", ""]))
    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        PDFDocumentLoader().load(blank_pdf)


def test_empty_corrupted_oversized_and_unsupported_files(tmp_path: Path) -> None:
    loader = CompositeDocumentLoader(max_file_size_bytes=1024)

    # Empty TXT and whitespace-only MD
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        loader.load(empty_txt)

    ws_md = tmp_path / "spaces.md"
    ws_md.write_text("   \n\t\n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        loader.load(ws_md)

    # Corrupted PDF header & broken PDF body
    bad_header_pdf = tmp_path / "fake.pdf"
    bad_header_pdf.write_bytes(b"NOT A REAL PDF FILE CONTENT")
    with pytest.raises(CorruptedDocumentError, match="valid PDF header"):
        loader.load(bad_header_pdf)

    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"%PDF-1.7\n%corrupted-truncated-stream\n")
    with pytest.raises(CorruptedDocumentError, match="corrupted"):
        loader.load(broken_pdf)

    # Binary null bytes disguised as .txt
    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"hello\x00world\x00binary")
    with pytest.raises(CorruptedDocumentError, match="null bytes"):
        loader.load(binary_txt)

    # Oversized file rejected before reading body
    big_txt = tmp_path / "big.txt"
    big_txt.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(FileTooLargeError):
        loader.load(big_txt)

    # Unsupported extension (.docx before registering a DOCX loader)
    docx_file = tmp_path / "sample.docx"
    docx_file.write_bytes(b"PK\x03\x04fake-docx")
    with pytest.raises(UnsupportedFileTypeError, match=".docx"):
        loader.load(docx_file)


def test_markdown_sections_and_extensible_docx_loader_registration(
    tmp_path: Path,
) -> None:
    fixture_md = (
        Path(__file__).resolve().parent.parent
        / "fixtures"
        / "knowledge"
        / "architecture_guide.md"
    )
    loaded = MarkdownDocumentLoader().load(fixture_md)
    assert loaded.title == "LEON Platform Handbook"
    section_titles = [p.section_title for p in loaded.pages]
    assert "Local Inference Strategy" in section_titles
    assert "Persistent Memory Design" in section_titles

    # Verify architecture allows registering a future DOCX loader cleanly.
    class StubDocxLoader:
        @property
        def supported_extensions(self) -> frozenset[str]:
            return frozenset({".docx"})

        def can_load(self, path: Path) -> bool:
            return path.suffix.lower() == ".docx"

        def load(self, path: Path) -> LoadedDocument:
            return LoadedDocument(
                filename=path.name,
                source_path=str(path),
                file_type="docx",
                file_size_bytes=path.stat().st_size,
                content_hash="stub-hash",
                pages=(ExtractedPage(page_number=None, text="DOCX extracted text"),),
                page_count=None,
                title=path.stem,
            )

    composite = CompositeDocumentLoader()
    composite.register_loader(StubDocxLoader())
    docx_file = tmp_path / "future.docx"
    docx_file.write_bytes(b"placeholder")
    doc = composite.load(docx_file)
    assert doc.file_type == "docx"
    assert doc.pages[0].text == "DOCX extracted text"


def test_large_document_chunking_preserves_bounds_and_overlap(
    tmp_path: Path,
) -> None:
    paragraphs = [
        f"Chapter {i}: Detailed engineering paragraph discussing topic_{i} "
        f"and system module reliability metrics across distributed nodes. " * 6
        for i in range(1, 35)
    ]
    large_file = tmp_path / "large_book.txt"
    large_file.write_text("\n\n".join(paragraphs), encoding="utf-8")

    loaded = TextDocumentLoader().load(large_file)
    chunker = TextChunker(chunk_size=600, chunk_overlap=100)
    chunks = chunker.chunk_document(loaded, doc_id="doc-large")

    assert len(chunks) >= 20
    assert all(len(c.content) <= 600 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert any("topic_28" in c.content for c in chunks)
