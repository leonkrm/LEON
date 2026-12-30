from pathlib import Path
from typing import Protocol, runtime_checkable

from modules.knowledge.models import (
    DocumentMetadata,
    LoadedDocument,
    RetrievedChunk,
    TextChunk,
)


@runtime_checkable
class DocumentLoader(Protocol):
    """Extensible interface for document format loaders (PDF, TXT, MD, future DOCX)."""

    @property
    def supported_extensions(self) -> frozenset[str]: ...

    def can_load(self, path: Path) -> bool: ...

    def load(self, path: Path) -> LoadedDocument: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Interface for dense vector embedding providers (CPU local, Ollama, or remote)."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def device(self) -> str: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Storage-agnostic interface for indexed document metadata and chunk embeddings."""

    def initialize(self) -> None: ...

    def health_check(self) -> bool: ...

    def close(self) -> None: ...

    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        *,
        embedding_model: str,
    ) -> DocumentMetadata: ...

    def get_document(self, doc_id: str) -> DocumentMetadata | None: ...

    def find_by_hash(self, content_hash: str) -> DocumentMetadata | None: ...

    def find_by_source(self, source_path: str) -> DocumentMetadata | None: ...

    def list_documents(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentMetadata]: ...

    def delete_document(self, doc_id: str) -> bool: ...

    def get_chunks_by_document(self, doc_id: str) -> list[TextChunk]: ...

    def search_similar(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        doc_ids: set[str] | None = None,
    ) -> list[tuple[TextChunk, DocumentMetadata, float]]: ...


@runtime_checkable
class Retriever(Protocol):
    """Interface for semantic/hybrid chunk retrieval across indexed documents."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: set[str] | None = None,
        min_score: float = 0.08,
    ) -> list[RetrievedChunk]: ...
