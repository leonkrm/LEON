from dataclasses import dataclass, field
from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_timestamp(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def estimate_tokens(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str
    section_title: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    source_path: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    pages: tuple[ExtractedPage, ...]
    page_count: int | None
    title: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentMetadata:
    doc_id: str
    filename: str
    source_path: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    page_count: int | None
    chunk_count: int
    title: str | None
    created_at: datetime
    updated_at: datetime
    warnings: tuple[str, ...] = ()
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    page_number: int | None
    section_title: str | None
    char_start: int
    char_end: int
    token_estimate: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: TextChunk
    document: DocumentMetadata
    score: float
    vector_score: float
    lexical_score: float


@dataclass(frozen=True)
class SourceCitation:
    citation_id: int
    doc_id: str
    filename: str
    title: str | None
    chunk_id: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    excerpt: str
    score: float


@dataclass(frozen=True)
class IngestResult:
    document: DocumentMetadata
    chunks_indexed: int
    reindexed: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    sources: tuple[SourceCitation, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    grounded: bool
    model: str | None = None
    provider: str | None = None
    refused_no_sources: bool = False
    injection_warnings: tuple[str, ...] = ()
