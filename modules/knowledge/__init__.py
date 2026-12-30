from modules.knowledge.chunker import TextChunker
from modules.knowledge.embeddings import (
    LocalMultilingualEmbeddingProvider,
    OllamaEmbeddingProvider,
)
from modules.knowledge.exceptions import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmbeddingError,
    EmptyDocumentError,
    FileTooLargeError,
    InsufficientMemoryError,
    KnowledgeError,
    KnowledgeStorageError,
    UnsupportedFileTypeError,
)
from modules.knowledge.hardware import HardwareMemoryGuard, MemorySnapshot
from modules.knowledge.interfaces import (
    DocumentLoader,
    EmbeddingProvider,
    Retriever,
    VectorStore,
)
from modules.knowledge.loaders import (
    CompositeDocumentLoader,
    DEFAULT_MAX_FILE_SIZE_BYTES,
    MarkdownDocumentLoader,
    PDFDocumentLoader,
    TextDocumentLoader,
)
from modules.knowledge.models import (
    DocumentMetadata,
    ExtractedPage,
    IngestResult,
    LoadedDocument,
    RAGAnswer,
    RetrievedChunk,
    SourceCitation,
    TextChunk,
)
from modules.knowledge.rag import (
    KnowledgeService,
    NO_SOURCES_REFUSAL_MESSAGE,
    RAGPipeline,
    RAG_SYSTEM_PROMPT,
)
from modules.knowledge.retriever import HybridRetriever
from modules.knowledge.security import (
    detect_prompt_injection,
    sanitize_document_excerpt,
    validate_answer_citations,
)
from modules.knowledge.vector_store import SQLiteVectorStore


__all__ = [
    "CompositeDocumentLoader",
    "CorruptedDocumentError",
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DocumentLoader",
    "DocumentMetadata",
    "DocumentNotFoundError",
    "DuplicateDocumentError",
    "EmbeddingError",
    "EmbeddingProvider",
    "EmptyDocumentError",
    "ExtractedPage",
    "FileTooLargeError",
    "HardwareMemoryGuard",
    "HybridRetriever",
    "IngestResult",
    "InsufficientMemoryError",
    "KnowledgeError",
    "KnowledgeService",
    "KnowledgeStorageError",
    "LoadedDocument",
    "LocalMultilingualEmbeddingProvider",
    "MarkdownDocumentLoader",
    "MemorySnapshot",
    "NO_SOURCES_REFUSAL_MESSAGE",
    "OllamaEmbeddingProvider",
    "PDFDocumentLoader",
    "RAGAnswer",
    "RAGPipeline",
    "RAG_SYSTEM_PROMPT",
    "RetrievedChunk",
    "Retriever",
    "SQLiteVectorStore",
    "SourceCitation",
    "TextChunk",
    "TextChunker",
    "TextDocumentLoader",
    "UnsupportedFileTypeError",
    "VectorStore",
    "detect_prompt_injection",
    "sanitize_document_excerpt",
    "validate_answer_citations",
]
