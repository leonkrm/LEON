from array import array
import json
import os
from pathlib import Path
import sqlite3
import stat
import threading

from modules.knowledge.exceptions import KnowledgeStorageError
from modules.knowledge.models import (
    DocumentMetadata,
    TextChunk,
    format_timestamp,
    parse_timestamp,
)


def _pack_vector(vector: list[float]) -> bytes:
    buf = array("f", vector)
    return buf.tobytes()


def _unpack_vector(blob: bytes) -> array:
    buf = array("f")
    buf.frombytes(blob)
    return buf


def _dot_product(vec_a: list[float], vec_b: array) -> float:
    if len(vec_a) != len(vec_b):
        return 0.0
    total = 0.0
    for a, b in zip(vec_a, vec_b):
        total += a * b
    return total


def _harden_private_dir(directory: Path) -> None:
    try:
        resolved = directory.resolve()
        st = resolved.stat()
    except OSError:
        return
    if not stat.S_ISDIR(st.st_mode):
        return
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return
    if st.st_mode & stat.S_ISVTX:
        return
    if resolved in {Path("/"), Path("/tmp").resolve(), Path.home().resolve()}:
        return
    try:
        os.chmod(resolved, 0o700)
    except OSError:
        pass


def _harden_sqlite_files(db_path: Path) -> None:
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        try:
            st = candidate.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            continue
        try:
            os.chmod(candidate, 0o600)
        except OSError:
            pass


class SQLiteVectorStore:
    """Dedicated SQLite vector store independent from Conversation and Memory."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path_str = str(db_path)
        self.is_in_memory = self.db_path_str == ":memory:"
        self.db_path = None if self.is_in_memory else Path(self.db_path_str)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn

        if not self.is_in_memory and self.db_path is not None:
            if self.db_path.exists() and self.db_path.is_dir():
                raise KnowledgeStorageError(
                    f"Knowledge database path is a directory: {self.db_path}"
                )
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                _harden_private_dir(self.db_path.parent)
                if not self.db_path.exists():
                    fd = os.open(
                        str(self.db_path),
                        os.O_CREAT | os.O_RDWR,
                        0o600,
                    )
                    os.close(fd)
            except OSError as error:
                raise KnowledgeStorageError(
                    f"Cannot create knowledge database directory: {error}"
                ) from error

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                self.db_path_str,
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            if not self.is_in_memory:
                conn.execute("PRAGMA journal_mode = WAL")
                if self.db_path is not None:
                    _harden_sqlite_files(self.db_path)
        except (sqlite3.Error, OSError) as error:
            if conn is not None:
                conn.close()
            raise KnowledgeStorageError(
                f"Failed to open knowledge database '{self.db_path_str}': {error}"
            ) from error

        self._conn = conn
        return conn

    def _require_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self.initialize()
        assert self._conn is not None
        return self._conn

    def initialize(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                check = conn.execute("PRAGMA quick_check").fetchone()
                if check is None or str(check[0]).lower() != "ok":
                    raise KnowledgeStorageError("Knowledge database is corrupted")

                conn.execute("BEGIN")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_documents (
                        doc_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        content_hash TEXT NOT NULL,
                        page_count INTEGER,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        title TEXT,
                        warnings_json TEXT NOT NULL DEFAULT '[]',
                        extra_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        page_number INTEGER,
                        section_title TEXT,
                        char_start INTEGER NOT NULL,
                        char_end INTEGER NOT NULL,
                        token_estimate INTEGER NOT NULL DEFAULT 0,
                        embedding_blob BLOB NOT NULL,
                        embedding_dim INTEGER NOT NULL,
                        embedding_model TEXT NOT NULL,
                        FOREIGN KEY (doc_id)
                            REFERENCES knowledge_documents(doc_id)
                            ON DELETE CASCADE
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_knowledge_docs_hash
                        ON knowledge_documents (content_hash)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_knowledge_docs_source
                        ON knowledge_documents (source_path)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_doc_idx
                        ON knowledge_chunks (doc_id, chunk_index)
                    """
                )
                conn.execute("COMMIT")
                if not self.is_in_memory and self.db_path is not None:
                    _harden_sqlite_files(self.db_path)
            except KnowledgeStorageError:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise KnowledgeStorageError(
                    f"Failed to initialize knowledge schema: {error}"
                ) from error

    def health_check(self) -> bool:
        with self._lock:
            try:
                conn = self._require_connection()
                row = conn.execute("SELECT 1").fetchone()
                return row is not None and row[0] == 1
            except (KnowledgeStorageError, sqlite3.Error):
                return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        *,
        embedding_model: str,
    ) -> DocumentMetadata:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")

        warnings_json = json.dumps(list(document.warnings), ensure_ascii=False)
        extra_json = json.dumps(document.extra, ensure_ascii=False)
        created_str = format_timestamp(document.created_at)
        updated_str = format_timestamp(document.updated_at)

        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    INSERT INTO knowledge_documents (
                        doc_id, filename, source_path, file_type,
                        file_size_bytes, content_hash, page_count,
                        chunk_count, title, warnings_json, extra_json,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        filename = excluded.filename,
                        source_path = excluded.source_path,
                        file_type = excluded.file_type,
                        file_size_bytes = excluded.file_size_bytes,
                        content_hash = excluded.content_hash,
                        page_count = excluded.page_count,
                        chunk_count = excluded.chunk_count,
                        title = excluded.title,
                        warnings_json = excluded.warnings_json,
                        extra_json = excluded.extra_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        document.doc_id,
                        document.filename,
                        document.source_path,
                        document.file_type,
                        document.file_size_bytes,
                        document.content_hash,
                        document.page_count,
                        len(chunks),
                        document.title,
                        warnings_json,
                        extra_json,
                        created_str,
                        updated_str,
                    ),
                )
                conn.execute(
                    "DELETE FROM knowledge_chunks WHERE doc_id = ?",
                    (document.doc_id,),
                )
                conn.executemany(
                    """
                    INSERT INTO knowledge_chunks (
                        chunk_id, doc_id, chunk_index, content,
                        page_number, section_title, char_start, char_end,
                        token_estimate, embedding_blob, embedding_dim,
                        embedding_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.page_number,
                            chunk.section_title,
                            chunk.char_start,
                            chunk.char_end,
                            chunk.token_estimate,
                            _pack_vector(vec),
                            len(vec),
                            embedding_model,
                        )
                        for chunk, vec in zip(chunks, embeddings)
                    ],
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise KnowledgeStorageError(
                    f"Failed to index document '{document.filename}': {error}"
                ) from error

        return document

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Failed to read document '{doc_id}': {error}"
                ) from error
        return self._row_to_document(row) if row is not None else None

    def find_by_hash(self, content_hash: str) -> DocumentMetadata | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE content_hash = ? LIMIT 1",
                    (content_hash,),
                ).fetchone()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Failed to look up document hash: {error}"
                ) from error
        return self._row_to_document(row) if row is not None else None

    def find_by_source(self, source_path: str) -> DocumentMetadata | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE source_path = ? LIMIT 1",
                    (source_path,),
                ).fetchone()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Failed to look up document source path: {error}"
                ) from error
        return self._row_to_document(row) if row is not None else None

    def list_documents(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentMetadata]:
        with self._lock:
            conn = self._require_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM knowledge_documents
                    ORDER BY updated_at DESC, filename ASC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Failed to list documents: {error}"
                ) from error
        return [self._row_to_document(row) for row in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    "DELETE FROM knowledge_documents WHERE doc_id = ?",
                    (doc_id,),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise KnowledgeStorageError(
                    f"Failed to delete document '{doc_id}': {error}"
                ) from error

    def get_chunks_by_document(self, doc_id: str) -> list[TextChunk]:
        with self._lock:
            conn = self._require_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT chunk_id, doc_id, chunk_index, content,
                           page_number, section_title, char_start,
                           char_end, token_estimate
                    FROM knowledge_chunks
                    WHERE doc_id = ?
                    ORDER BY chunk_index ASC
                    """,
                    (doc_id,),
                ).fetchall()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Failed to load chunks for '{doc_id}': {error}"
                ) from error
        return [self._row_to_chunk(row) for row in rows]

    def search_similar(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        doc_ids: set[str] | None = None,
    ) -> list[tuple[TextChunk, DocumentMetadata, float]]:
        if not query_embedding or top_k < 1:
            return []

        with self._lock:
            conn = self._require_connection()
            try:
                if doc_ids:
                    placeholders = ", ".join("?" for _ in doc_ids)
                    params = tuple(sorted(doc_ids))
                    doc_rows = conn.execute(
                        f"SELECT * FROM knowledge_documents WHERE doc_id IN ({placeholders})",
                        params,
                    ).fetchall()
                    chunk_rows = conn.execute(
                        f"""
                        SELECT chunk_id, doc_id, chunk_index, content,
                               page_number, section_title, char_start,
                               char_end, token_estimate, embedding_blob
                        FROM knowledge_chunks
                        WHERE doc_id IN ({placeholders})
                        """,
                        params,
                    ).fetchall()
                else:
                    doc_rows = conn.execute(
                        "SELECT * FROM knowledge_documents"
                    ).fetchall()
                    chunk_rows = conn.execute(
                        """
                        SELECT chunk_id, doc_id, chunk_index, content,
                               page_number, section_title, char_start,
                               char_end, token_estimate, embedding_blob
                        FROM knowledge_chunks
                        """
                    ).fetchall()
            except sqlite3.Error as error:
                raise KnowledgeStorageError(
                    f"Vector search failed: {error}"
                ) from error

        docs_by_id = {
            row["doc_id"]: self._row_to_document(row) for row in doc_rows
        }
        scored: list[tuple[TextChunk, DocumentMetadata, float]] = []

        for row in chunk_rows:
            doc = docs_by_id.get(row["doc_id"])
            if doc is None:
                continue
            vec = _unpack_vector(row["embedding_blob"])
            sim = _dot_product(query_embedding, vec)
            scored.append((self._row_to_chunk(row), doc, max(0.0, float(sim))))

        scored.sort(key=lambda item: (item[2], -item[0].chunk_index), reverse=True)
        return scored[:top_k]

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentMetadata:
        try:
            raw_warnings = json.loads(row["warnings_json"])
            warnings = (
                tuple(str(w) for w in raw_warnings)
                if isinstance(raw_warnings, list)
                else ()
            )
        except ValueError:
            warnings = ()

        try:
            raw_extra = json.loads(row["extra_json"])
            extra = (
                {str(k): str(v) for k, v in raw_extra.items()}
                if isinstance(raw_extra, dict)
                else {}
            )
        except ValueError:
            extra = {}

        return DocumentMetadata(
            doc_id=row["doc_id"],
            filename=row["filename"],
            source_path=row["source_path"],
            file_type=row["file_type"],
            file_size_bytes=int(row["file_size_bytes"]),
            content_hash=row["content_hash"],
            page_count=(
                int(row["page_count"]) if row["page_count"] is not None else None
            ),
            chunk_count=int(row["chunk_count"]),
            title=row["title"],
            created_at=parse_timestamp(row["created_at"]),
            updated_at=parse_timestamp(row["updated_at"]),
            warnings=warnings,
            extra=extra,
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> TextChunk:
        return TextChunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            chunk_index=int(row["chunk_index"]),
            content=row["content"],
            page_number=(
                int(row["page_number"])
                if row["page_number"] is not None
                else None
            ),
            section_title=row["section_title"],
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            token_estimate=int(row["token_estimate"]),
        )
