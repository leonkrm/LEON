class KnowledgeError(RuntimeError):
    """Base exception for all Knowledge Base & RAG operations."""


class UnsupportedFileTypeError(KnowledgeError):
    """Raised when attempting to ingest an unsupported file format."""


class FileTooLargeError(KnowledgeError):
    """Raised when a document exceeds the configured maximum file size."""


class EmptyDocumentError(KnowledgeError):
    """Raised when a document yields no extractable text."""


class CorruptedDocumentError(KnowledgeError):
    """Raised when a document is unreadable, malformed, or binary-corrupted."""


class DuplicateDocumentError(KnowledgeError):
    """Raised when an identical document (matching content hash) is already indexed."""


class DocumentNotFoundError(KnowledgeError):
    """Raised when a requested document does not exist in the index."""


class EmbeddingError(KnowledgeError):
    """Raised when generating vector embeddings fails."""


class InsufficientMemoryError(EmbeddingError):
    """Raised when GPU/RAM resources are insufficient for a requested embedding mode."""


class KnowledgeStorageError(KnowledgeError):
    """Raised when the vector store is unavailable or corrupted."""
