# ADR-0003: Independent Knowledge Base & RAG Architecture

**Date:** 2026-12-30  
**Status:** Accepted (Stage 5)

## Context

LEON needs local document ingestion and Retrieval-Augmented Generation (RAG) for `.pdf`, `.txt`, and `.md` files (extensible to `.docx` and other formats) while operating on 16 GB RAM and an RTX 4050 Laptop with 6 GB VRAM (where `qwen3:8b` already occupies ~5.2 GB VRAM).

## Technology Decisions

1. **PDF Extraction — `pypdf`:**
   - Pure Python, tiny footprint (~300 KB), Python 3.13 compatible, provides page-by-page extraction for exact 1-based page source attribution and clean error handling on corrupted PDFs.
2. **Vector Storage — Dedicated `SQLiteVectorStore` (`data/leon_knowledge.db`):**
   - Completely independent from `modules/memory/` (`data/leon_memory.db`).
   - Stores dense float32 embeddings as compact binary BLOBs (`array('f')`) behind the `VectorStore` Protocol so `pgvector` or `Qdrant` can be plugged in later without touching retrieval or RAG logic.
   - Avoids heavy vector-DB runtime dependencies (e.g. ChromaDB's ~40 transitive packages and 300+ MB idle RAM overhead).
3. **Embeddings — CPU-First Hybrid Strategy + `HardwareMemoryGuard`:**
   - Default `LocalMultilingualEmbeddingProvider` runs strictly on CPU (`0 MB VRAM`, `< 10 MB RAM`) using Unicode word + character 3–5-gram dense embeddings paired with hybrid vector+lexical retrieval in `HybridRetriever`.
   - `OllamaEmbeddingProvider` is provided behind the same `EmbeddingProvider` Protocol and consults `HardwareMemoryGuard` (`/proc/meminfo` + optional `nvidia-smi`) before allowing GPU execution, defaulting to CPU (`num_gpu=0`) when free VRAM is below threshold.
4. **Prompt-Injection Defense & Source Attribution:**
   - Document excerpts are treated strictly as untrusted data inside `<untrusted_document_excerpts>` blocks in the user turn (never injected into system instructions), with delimiter sanitization and explicit system rules forbidding instruction execution from document text.
   - When no relevant chunks pass `min_score`, `RAGPipeline` refuses to answer rather than inventing facts or sources. `SourceCitation` objects are constructed deterministically from verified retrieved chunk metadata so the LLM cannot forge or substitute sources.
