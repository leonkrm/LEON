from datetime import datetime
from typing import Protocol, runtime_checkable

from modules.memory.models import (
    MemoryEntry,
    MemoryMetadataRecord,
    MemoryStats,
    MessageRecord,
    SessionRecord,
    UserPreference,
)


@runtime_checkable
class MemoryRepository(Protocol):
    """Storage-agnostic repository interface for LEON Persistent Memory.

    Designed with relational ANSI SQL semantics so SQLite can be replaced
    by PostgreSQL without changing business logic or API layers.
    """

    # Lifecycle & diagnostics
    def initialize(self) -> None: ...
    def health_check(self) -> bool: ...
    def close(self) -> None: ...
    def get_schema_version(self) -> int: ...

    # 1. Conversation History
    def create_session(
        self,
        session_id: str,
        *,
        language: str = "auto",
        title: str | None = None,
        now: datetime | None = None,
    ) -> SessionRecord: ...

    def get_session(self, session_id: str) -> SessionRecord | None: ...

    def list_sessions(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SessionRecord]: ...

    def update_session(
        self,
        session_id: str,
        *,
        language: str | None = None,
        title: str | None = None,
        now: datetime | None = None,
    ) -> SessionRecord: ...

    def delete_session(self, session_id: str) -> bool: ...

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        token_estimate: int,
        now: datetime | None = None,
    ) -> MessageRecord: ...

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[MessageRecord]: ...

    def count_messages(self, session_id: str) -> int: ...

    # 2. User Preferences
    def set_preference(
        self,
        key: str,
        value: str,
        *,
        value_type: str = "str",
        now: datetime | None = None,
    ) -> UserPreference: ...

    def get_preference(self, key: str) -> UserPreference | None: ...

    def list_preferences(self) -> list[UserPreference]: ...

    def delete_preference(self, key: str) -> bool: ...

    # 3. Long-term Memory
    def add_memory(self, entry: MemoryEntry) -> MemoryEntry: ...

    def get_memory(self, memory_id: str) -> MemoryEntry | None: ...

    def list_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryEntry]: ...

    def search_memories(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]: ...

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
    ) -> MemoryEntry: ...

    def delete_memory(self, memory_id: str) -> bool: ...

    # 4. Memory Metadata
    def set_metadata(
        self,
        key: str,
        value: str,
        *,
        now: datetime | None = None,
    ) -> MemoryMetadataRecord: ...

    def get_metadata(self, key: str) -> MemoryMetadataRecord | None: ...

    def list_metadata(self) -> list[MemoryMetadataRecord]: ...

    def delete_metadata(self, key: str) -> bool: ...

    def get_stats(self) -> MemoryStats: ...
