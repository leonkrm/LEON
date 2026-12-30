from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import stat
import threading

from modules.memory.exceptions import (
    MemoryMigrationError,
    MemoryNotFoundError,
    MemoryStorageError,
)
from modules.memory.migrations import SQLiteMigrationRunner
from modules.memory.models import (
    MemoryEntry,
    MemoryMetadataRecord,
    MemoryStats,
    MessageRecord,
    SessionRecord,
    UserPreference,
    format_timestamp,
    parse_timestamp,
    utc_now,
)


def _escape_like(term: str) -> str:
    return (
        term.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _unicode_lower(value: str | None) -> str | None:
    if value is None:
        return None
    return value.casefold()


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


class SQLiteMemoryRepository:
    """SQLite implementation of the MemoryRepository interface."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        migrations_dir: Path | None = None,
    ) -> None:
        self.db_path_str = str(db_path)
        self.is_in_memory = self.db_path_str == ":memory:"
        self.db_path = None if self.is_in_memory else Path(self.db_path_str)
        self._migration_runner = SQLiteMigrationRunner(migrations_dir)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn

        if not self.is_in_memory and self.db_path is not None:
            if self.db_path.exists() and self.db_path.is_dir():
                raise MemoryStorageError(
                    f"Database path is a directory: {self.db_path}"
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
                raise MemoryStorageError(
                    f"Cannot create database directory {self.db_path.parent}: {error}"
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
            conn.create_function("unicode_lower", 1, _unicode_lower)
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            if not self.is_in_memory:
                conn.execute("PRAGMA journal_mode = WAL")
                if self.db_path is not None:
                    _harden_sqlite_files(self.db_path)
        except (sqlite3.Error, OSError) as error:
            if conn is not None:
                conn.close()
            raise MemoryStorageError(
                f"Failed to open SQLite database '{self.db_path_str}': {error}"
            ) from error

        self._conn = conn
        return conn

    def _verify_integrity(self, conn: sqlite3.Connection) -> None:
        try:
            row = conn.execute("PRAGMA quick_check").fetchone()
        except sqlite3.Error as error:
            raise MemoryStorageError(
                f"SQLite database integrity check failed: {error}"
            ) from error

        if row is None or str(row[0]).lower() != "ok":
            detail = row[0] if row is not None else "unknown"
            raise MemoryStorageError(
                f"SQLite database is corrupted: {detail}"
            )

    def _require_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self.initialize()
        assert self._conn is not None
        return self._conn

    def initialize(self, *, target_version: int | None = None) -> None:
        with self._lock:
            conn = self._connect()
            try:
                self._verify_integrity(conn)
                self._migration_runner.apply(
                    conn,
                    target_version=target_version,
                )
                version = self._migration_runner.get_current_version(conn)
                if version >= 1:
                    now_str = format_timestamp(utc_now())
                    conn.execute("BEGIN")
                    for key, value in (
                        ("storage_backend", "sqlite"),
                        ("schema_version", str(version)),
                    ):
                        conn.execute(
                            """
                            INSERT INTO memory_metadata (meta_key, meta_value, updated_at)
                            VALUES (?, ?, ?)
                            ON CONFLICT(meta_key) DO UPDATE SET
                                meta_value = excluded.meta_value,
                                updated_at = excluded.updated_at
                            """,
                            (key, value, now_str),
                        )
                    conn.execute("COMMIT")
                if not self.is_in_memory and self.db_path is not None:
                    _harden_sqlite_files(self.db_path)
            except MemoryMigrationError:
                raise
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to initialize SQLite storage: {error}"
                ) from error

    def health_check(self) -> bool:
        with self._lock:
            try:
                conn = self._require_connection()
                row = conn.execute("SELECT 1").fetchone()
                return row is not None and row[0] == 1
            except (MemoryStorageError, sqlite3.Error):
                return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def get_schema_version(self) -> int:
        with self._lock:
            conn = self._require_connection()
            return self._migration_runner.get_current_version(conn)

    # ------------------------------------------------------------------
    # 1. Conversation History
    # ------------------------------------------------------------------

    def create_session(
        self,
        session_id: str,
        *,
        language: str = "auto",
        title: str | None = None,
        now: datetime | None = None,
    ) -> SessionRecord:
        ts = now or utc_now()
        ts_str = format_timestamp(ts)

        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    INSERT INTO conversation_sessions (
                        session_id, language, title, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, language, title, ts_str, ts_str),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to create session '{session_id}': {error}"
                ) from error

        return SessionRecord(
            session_id=session_id,
            language=language,
            title=title,
            created_at=parse_timestamp(ts_str),
            updated_at=parse_timestamp(ts_str),
        )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    """
                    SELECT session_id, language, title, created_at, updated_at
                    FROM conversation_sessions
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to fetch session '{session_id}': {error}"
                ) from error

        if row is None:
            return None

        return self._row_to_session(row)

    def list_sessions(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SessionRecord]:
        with self._lock:
            conn = self._require_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT session_id, language, title, created_at, updated_at
                    FROM conversation_sessions
                    ORDER BY updated_at DESC, session_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to list sessions: {error}"
                ) from error

        return [self._row_to_session(row) for row in rows]

    def update_session(
        self,
        session_id: str,
        *,
        language: str | None = None,
        title: str | None = None,
        now: datetime | None = None,
    ) -> SessionRecord:
        ts_str = format_timestamp(now or utc_now())

        with self._lock:
            conn = self._require_connection()
            existing = self.get_session(session_id)
            if existing is None:
                raise MemoryNotFoundError("Conversation session not found")

            new_language = language if language is not None else existing.language
            new_title = title if title is not None else existing.title

            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    UPDATE conversation_sessions
                    SET language = ?, title = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (new_language, new_title, ts_str, session_id),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to update session '{session_id}': {error}"
                ) from error

        return SessionRecord(
            session_id=session_id,
            language=new_language,
            title=new_title,
            created_at=existing.created_at,
            updated_at=parse_timestamp(ts_str),
        )

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    "DELETE FROM conversation_sessions WHERE session_id = ?",
                    (session_id,),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to delete session '{session_id}': {error}"
                ) from error

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        token_estimate: int,
        now: datetime | None = None,
    ) -> MessageRecord:
        ts_str = format_timestamp(now or utc_now())

        with self._lock:
            conn = self._require_connection()
            if self.get_session(session_id) is None:
                raise MemoryNotFoundError("Conversation session not found")

            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    """
                    INSERT INTO conversation_messages (
                        session_id, role, content, token_estimate, created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, role, content, token_estimate, ts_str),
                )
                conn.execute(
                    """
                    UPDATE conversation_sessions
                    SET updated_at = ?
                    WHERE session_id = ?
                    """,
                    (ts_str, session_id),
                )
                conn.execute("COMMIT")
                message_id = cursor.lastrowid
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to save message for session '{session_id}': {error}"
                ) from error

        return MessageRecord(
            id=message_id,
            session_id=session_id,
            role=role,
            content=content,
            token_estimate=token_estimate,
            created_at=parse_timestamp(ts_str),
        )

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[MessageRecord]:
        with self._lock:
            conn = self._require_connection()
            if self.get_session(session_id) is None:
                raise MemoryNotFoundError("Conversation session not found")

            try:
                if limit is None:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, role, content, token_estimate, created_at
                        FROM conversation_messages
                        WHERE session_id = ?
                        ORDER BY id ASC
                        """,
                        (session_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, role, content, token_estimate, created_at
                        FROM (
                            SELECT id, session_id, role, content, token_estimate, created_at
                            FROM conversation_messages
                            WHERE session_id = ?
                            ORDER BY id DESC
                            LIMIT ?
                        )
                        ORDER BY id ASC
                        """,
                        (session_id, limit),
                    ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to load messages for session '{session_id}': {error}"
                ) from error

        return [self._row_to_message(row) for row in rows]

    def count_messages(self, session_id: str) -> int:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) FROM conversation_messages WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to count messages for session '{session_id}': {error}"
                ) from error

        return int(row[0]) if row is not None else 0

    # ------------------------------------------------------------------
    # 2. User Preferences
    # ------------------------------------------------------------------

    def set_preference(
        self,
        key: str,
        value: str,
        *,
        value_type: str = "str",
        now: datetime | None = None,
    ) -> UserPreference:
        ts_str = format_timestamp(now or utc_now())

        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    INSERT INTO user_preferences (
                        pref_key, pref_value, value_type, updated_at
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(pref_key) DO UPDATE SET
                        pref_value = excluded.pref_value,
                        value_type = excluded.value_type,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, value_type, ts_str),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to save preference '{key}': {error}"
                ) from error

        return UserPreference(
            key=key,
            value=value,
            value_type=value_type,
            updated_at=parse_timestamp(ts_str),
        )

    def get_preference(self, key: str) -> UserPreference | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    """
                    SELECT pref_key, pref_value, value_type, updated_at
                    FROM user_preferences
                    WHERE pref_key = ?
                    """,
                    (key,),
                ).fetchone()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to read preference '{key}': {error}"
                ) from error

        if row is None:
            return None

        return self._row_to_preference(row)

    def list_preferences(self) -> list[UserPreference]:
        with self._lock:
            conn = self._require_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT pref_key, pref_value, value_type, updated_at
                    FROM user_preferences
                    ORDER BY pref_key ASC
                    """
                ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to list preferences: {error}"
                ) from error

        return [self._row_to_preference(row) for row in rows]

    def delete_preference(self, key: str) -> bool:
        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    "DELETE FROM user_preferences WHERE pref_key = ?",
                    (key,),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to delete preference '{key}': {error}"
                ) from error

    # ------------------------------------------------------------------
    # 3. Long-term Memory
    # ------------------------------------------------------------------

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry:
        tags_json = json.dumps(list(entry.tags), ensure_ascii=False)
        created_str = format_timestamp(entry.created_at)
        updated_str = format_timestamp(entry.updated_at)

        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    INSERT INTO long_term_memories (
                        memory_id, category, content, importance,
                        source_session_id, tags_json, is_confirmed,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.memory_id,
                        entry.category,
                        entry.content,
                        entry.importance,
                        entry.source_session_id,
                        tags_json,
                        1 if entry.is_confirmed else 0,
                        created_str,
                        updated_str,
                    ),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to add long-term memory '{entry.memory_id}': {error}"
                ) from error

        return entry

    def get_memory(self, memory_id: str) -> MemoryEntry | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    """
                    SELECT memory_id, category, content, importance,
                           source_session_id, tags_json, is_confirmed,
                           created_at, updated_at
                    FROM long_term_memories
                    WHERE memory_id = ?
                    """,
                    (memory_id,),
                ).fetchone()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to read memory '{memory_id}': {error}"
                ) from error

        if row is None:
            return None

        return self._row_to_memory(row)

    def list_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryEntry]:
        with self._lock:
            conn = self._require_connection()
            try:
                if category is None:
                    rows = conn.execute(
                        """
                        SELECT memory_id, category, content, importance,
                               source_session_id, tags_json, is_confirmed,
                               created_at, updated_at
                        FROM long_term_memories
                        ORDER BY importance DESC, updated_at DESC, memory_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (limit, offset),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT memory_id, category, content, importance,
                               source_session_id, tags_json, is_confirmed,
                               created_at, updated_at
                        FROM long_term_memories
                        WHERE category = ?
                        ORDER BY importance DESC, updated_at DESC, memory_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (category, limit, offset),
                    ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to list memories: {error}"
                ) from error

        return [self._row_to_memory(row) for row in rows]

    def search_memories(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        pattern = f"%{_escape_like(query.strip().casefold())}%"

        with self._lock:
            conn = self._require_connection()
            try:
                if category is None:
                    rows = conn.execute(
                        """
                        SELECT memory_id, category, content, importance,
                               source_session_id, tags_json, is_confirmed,
                               created_at, updated_at
                        FROM long_term_memories
                        WHERE unicode_lower(content) LIKE ? ESCAPE '\\'
                           OR unicode_lower(tags_json) LIKE ? ESCAPE '\\'
                        ORDER BY importance DESC, updated_at DESC, memory_id ASC
                        LIMIT ?
                        """,
                        (pattern, pattern, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT memory_id, category, content, importance,
                               source_session_id, tags_json, is_confirmed,
                               created_at, updated_at
                        FROM long_term_memories
                        WHERE category = ?
                          AND (
                              unicode_lower(content) LIKE ? ESCAPE '\\'
                              OR unicode_lower(tags_json) LIKE ? ESCAPE '\\'
                          )
                        ORDER BY importance DESC, updated_at DESC, memory_id ASC
                        LIMIT ?
                        """,
                        (category, pattern, pattern, limit),
                    ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to search memories: {error}"
                ) from error

        return [self._row_to_memory(row) for row in rows]

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        tags: tuple[str, ...] | None = None,
        is_confirmed: bool | None = None,
        now: datetime | None = None,
    ) -> MemoryEntry:
        ts_str = format_timestamp(now or utc_now())

        with self._lock:
            conn = self._require_connection()
            existing = self.get_memory(memory_id)
            if existing is None:
                raise MemoryNotFoundError("Memory entry not found")

            new_content = content if content is not None else existing.content
            new_category = category if category is not None else existing.category
            new_importance = (
                importance if importance is not None else existing.importance
            )
            new_tags = tags if tags is not None else existing.tags
            new_confirmed = (
                is_confirmed if is_confirmed is not None else existing.is_confirmed
            )
            tags_json = json.dumps(list(new_tags), ensure_ascii=False)

            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    UPDATE long_term_memories
                    SET category = ?, content = ?, importance = ?,
                        tags_json = ?, is_confirmed = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (
                        new_category,
                        new_content,
                        new_importance,
                        tags_json,
                        1 if new_confirmed else 0,
                        ts_str,
                        memory_id,
                    ),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to update memory '{memory_id}': {error}"
                ) from error

        return MemoryEntry(
            memory_id=memory_id,
            category=new_category,
            content=new_content,
            importance=new_importance,
            source_session_id=existing.source_session_id,
            tags=new_tags,
            is_confirmed=new_confirmed,
            created_at=existing.created_at,
            updated_at=parse_timestamp(ts_str),
        )

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    "DELETE FROM long_term_memories WHERE memory_id = ?",
                    (memory_id,),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to delete memory '{memory_id}': {error}"
                ) from error

    # ------------------------------------------------------------------
    # 4. Memory Metadata
    # ------------------------------------------------------------------

    def set_metadata(
        self,
        key: str,
        value: str,
        *,
        now: datetime | None = None,
    ) -> MemoryMetadataRecord:
        ts_str = format_timestamp(now or utc_now())

        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                conn.execute(
                    """
                    INSERT INTO memory_metadata (meta_key, meta_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(meta_key) DO UPDATE SET
                        meta_value = excluded.meta_value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, ts_str),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to save metadata '{key}': {error}"
                ) from error

        return MemoryMetadataRecord(
            key=key,
            value=value,
            updated_at=parse_timestamp(ts_str),
        )

    def get_metadata(self, key: str) -> MemoryMetadataRecord | None:
        with self._lock:
            conn = self._require_connection()
            try:
                row = conn.execute(
                    """
                    SELECT meta_key, meta_value, updated_at
                    FROM memory_metadata
                    WHERE meta_key = ?
                    """,
                    (key,),
                ).fetchone()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to read metadata '{key}': {error}"
                ) from error

        if row is None:
            return None

        return self._row_to_metadata(row)

    def list_metadata(self) -> list[MemoryMetadataRecord]:
        with self._lock:
            conn = self._require_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT meta_key, meta_value, updated_at
                    FROM memory_metadata
                    ORDER BY meta_key ASC
                    """
                ).fetchall()
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to list metadata: {error}"
                ) from error

        return [self._row_to_metadata(row) for row in rows]

    def delete_metadata(self, key: str) -> bool:
        with self._lock:
            conn = self._require_connection()
            try:
                conn.execute("BEGIN")
                cursor = conn.execute(
                    "DELETE FROM memory_metadata WHERE meta_key = ?",
                    (key,),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryStorageError(
                    f"Failed to delete metadata '{key}': {error}"
                ) from error

    def get_stats(self) -> MemoryStats:
        with self._lock:
            conn = self._require_connection()
            try:
                sessions_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM conversation_sessions"
                    ).fetchone()[0]
                )
                messages_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM conversation_messages"
                    ).fetchone()[0]
                )
                preferences_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM user_preferences"
                    ).fetchone()[0]
                )
                memories_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM long_term_memories"
                    ).fetchone()[0]
                )
                schema_version = self._migration_runner.get_current_version(conn)
            except sqlite3.Error as error:
                raise MemoryStorageError(
                    f"Failed to collect memory stats: {error}"
                ) from error

        return MemoryStats(
            sessions_count=sessions_count,
            messages_count=messages_count,
            preferences_count=preferences_count,
            long_term_memories_count=memories_count,
            schema_version=schema_version,
        )

    # ------------------------------------------------------------------
    # Row Mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"],
            language=row["language"],
            title=row["title"],
            created_at=parse_timestamp(row["created_at"]),
            updated_at=parse_timestamp(row["updated_at"]),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            id=int(row["id"]),
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            token_estimate=int(row["token_estimate"]),
            created_at=parse_timestamp(row["created_at"]),
        )

    @staticmethod
    def _row_to_preference(row: sqlite3.Row) -> UserPreference:
        return UserPreference(
            key=row["pref_key"],
            value=row["pref_value"],
            value_type=row["value_type"],
            updated_at=parse_timestamp(row["updated_at"]),
        )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryEntry:
        try:
            raw_tags = json.loads(row["tags_json"])
            tags = tuple(str(tag) for tag in raw_tags) if isinstance(raw_tags, list) else ()
        except ValueError:
            tags = ()

        return MemoryEntry(
            memory_id=row["memory_id"],
            category=row["category"],
            content=row["content"],
            importance=int(row["importance"]),
            source_session_id=row["source_session_id"],
            tags=tags,
            is_confirmed=bool(row["is_confirmed"]),
            created_at=parse_timestamp(row["created_at"]),
            updated_at=parse_timestamp(row["updated_at"]),
        )

    @staticmethod
    def _row_to_metadata(row: sqlite3.Row) -> MemoryMetadataRecord:
        return MemoryMetadataRecord(
            key=row["meta_key"],
            value=row["meta_value"],
            updated_at=parse_timestamp(row["updated_at"]),
        )
