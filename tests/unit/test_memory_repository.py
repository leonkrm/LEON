from datetime import datetime, timezone
from pathlib import Path

import pytest

from modules.memory import (
    MemoryEntry,
    MemoryNotFoundError,
    MemoryRepository,
    MemoryStorageError,
    SQLiteMemoryRepository,
)


def test_sqlite_repository_implements_protocol(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "proto.db")
    assert isinstance(repo, MemoryRepository)
    repo.close()


def test_database_creation_and_all_four_domains_crud_and_restart(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "nested" / "leon_memory.db"
    repo = SQLiteMemoryRepository(db_file)
    repo.initialize()

    assert db_file.exists()
    assert repo.health_check() is True
    assert repo.get_schema_version() == 2

    # 1. Conversation History (sessions + messages + timestamps)
    t1 = datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 30, 10, 1, 0, tzinfo=timezone.utc)
    session = repo.create_session("s-1", language="ru", title="Первая", now=t1)
    assert session.created_at == t1
    assert session.updated_at == t1

    msg1 = repo.add_message("s-1", "user", "Привет", token_estimate=2, now=t1)
    msg2 = repo.add_message("s-1", "assistant", "Привет! Я LEON.", token_estimate=4, now=t2)
    assert msg1.id is not None and msg2.id is not None and msg2.id > msg1.id
    assert repo.count_messages("s-1") == 2

    updated_session = repo.update_session("s-1", language="kk", title="Обновлённая", now=t2)
    assert updated_session.language == "kk"
    assert updated_session.title == "Обновлённая"

    # 2. User Preferences
    pref = repo.set_preference("ui.theme", "dark", value_type="str", now=t1)
    assert pref.value == "dark"
    repo.set_preference("ui.theme", "solarized", value_type="str", now=t2)
    assert repo.get_preference("ui.theme").value == "solarized"  # type: ignore[union-attr]

    # 3. Long-term Memory
    entry = MemoryEntry(
        memory_id="mem-1",
        category="project",
        content="Пользователь разрабатывает платформу LEON на Fedora 45",
        importance=5,
        source_session_id="s-1",
        tags=("leon", "fedora"),
        is_confirmed=True,
        created_at=t1,
        updated_at=t1,
    )
    repo.add_memory(entry)
    updated_mem = repo.update_memory(
        "mem-1",
        content="Пользователь разрабатывает платформу LEON на Fedora 45 и Python 3.13",
        importance=4,
        tags=("leon", "python"),
        now=t2,
    )
    assert updated_mem.importance == 4
    assert updated_mem.tags == ("leon", "python")

    # 4. Memory Metadata
    repo.set_metadata("retention.policy", "manual", now=t1)
    assert repo.get_metadata("retention.policy").value == "manual"  # type: ignore[union-attr]
    assert repo.get_metadata("storage_backend").value == "sqlite"  # type: ignore[union-attr]

    repo.close()

    # Simulate full restart: brand-new repository instance pointing at same DB file.
    reopened = SQLiteMemoryRepository(db_file)
    reopened.initialize()
    try:
        recovered_session = reopened.get_session("s-1")
        assert recovered_session is not None
        assert recovered_session.language == "kk"
        assert recovered_session.title == "Обновлённая"

        recovered_msgs = reopened.get_messages("s-1")
        assert [(m.role, m.content) for m in recovered_msgs] == [
            ("user", "Привет"),
            ("assistant", "Привет! Я LEON."),
        ]

        assert reopened.get_preference("ui.theme").value == "solarized"  # type: ignore[union-attr]
        recovered_mem = reopened.get_memory("mem-1")
        assert recovered_mem is not None
        assert "Python 3.13" in recovered_mem.content
        assert reopened.get_metadata("retention.policy").value == "manual"  # type: ignore[union-attr]

        stats = reopened.get_stats()
        assert stats.sessions_count == 1
        assert stats.messages_count == 2
        assert stats.preferences_count == 1
        assert stats.long_term_memories_count == 1
        assert stats.schema_version == 2

        # Deleting session cascades messages, preserves long-term memory with source_session_id=None.
        assert reopened.delete_session("s-1") is True
        assert reopened.delete_session("s-1") is False
        assert reopened.get_session("s-1") is None
        assert reopened.count_messages("s-1") == 0

        surviving_mem = reopened.get_memory("mem-1")
        assert surviving_mem is not None
        assert surviving_mem.source_session_id is None

        # Delete preference, memory, metadata.
        assert reopened.delete_preference("ui.theme") is True
        assert reopened.get_preference("ui.theme") is None
        assert reopened.delete_memory("mem-1") is True
        assert reopened.get_memory("mem-1") is None
        assert reopened.delete_metadata("retention.policy") is True
        assert reopened.get_metadata("retention.policy") is None
    finally:
        reopened.close()


def test_session_isolation_and_limit_ordering(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "isolation.db")
    repo.initialize()
    try:
        repo.create_session("session-a")
        repo.create_session("session-b")

        repo.add_message("session-a", "user", "A1", token_estimate=1)
        repo.add_message("session-b", "user", "B1", token_estimate=1)
        repo.add_message("session-a", "assistant", "A2", token_estimate=1)
        repo.add_message("session-a", "user", "A3", token_estimate=1)

        assert [m.content for m in repo.get_messages("session-a")] == ["A1", "A2", "A3"]
        assert [m.content for m in repo.get_messages("session-a", limit=2)] == ["A2", "A3"]
        assert [m.content for m in repo.get_messages("session-b")] == ["B1"]

        repo.delete_session("session-a")
        assert [m.content for m in repo.get_messages("session-b")] == ["B1"]

        with pytest.raises(MemoryNotFoundError):
            repo.get_messages("session-a")
    finally:
        repo.close()


def test_unicode_case_insensitive_search_and_like_escaping(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "search.db")
    repo.initialize()
    now = datetime(2026, 12, 30, 11, 0, 0, tzinfo=timezone.utc)
    try:
        repo.add_memory(
            MemoryEntry(
                memory_id="m-ru",
                category="fact",
                content="Любимый редактор: Neovim и терминал Alacritty",
                importance=4,
                source_session_id=None,
                tags=("инструменты", "linux"),
                is_confirmed=True,
                created_at=now,
                updated_at=now,
            )
        )
        repo.add_memory(
            MemoryEntry(
                memory_id="m-pct",
                category="note",
                content="План готовности 100% на Stage_2",
                importance=3,
                source_session_id=None,
                tags=("план",),
                is_confirmed=True,
                created_at=now,
                updated_at=now,
            )
        )

        # Cyrillic case-insensitive match.
        ru_matches = repo.search_memories("любимый РЕДАКТОР")
        assert [m.memory_id for m in ru_matches] == ["m-ru"]

        # Tag match + category filter.
        tag_matches = repo.search_memories("ИНСТРУМЕНТЫ", category="fact")
        assert [m.memory_id for m in tag_matches] == ["m-ru"]
        assert repo.search_memories("инструменты", category="note") == []

        # Literal '%' and '_' must not act as wildcards matching unrelated records.
        pct_matches = repo.search_memories("100%")
        assert [m.memory_id for m in pct_matches] == ["m-pct"]
        underscore_matches = repo.search_memories("Stage_2")
        assert [m.memory_id for m in underscore_matches] == ["m-pct"]
    finally:
        repo.close()


def test_corrupted_and_inaccessible_database_errors(tmp_path: Path) -> None:
    # 1. Corrupted database file (invalid bytes).
    corrupted_file = tmp_path / "corrupted.db"
    corrupted_file.write_bytes(b"THIS IS NOT A VALID SQLITE FILE" * 64)

    corrupted_repo = SQLiteMemoryRepository(corrupted_file)
    with pytest.raises(MemoryStorageError):
        corrupted_repo.initialize()
    assert corrupted_repo.health_check() is False
    corrupted_repo.close()

    # 2. Database path points to a directory instead of a file.
    dir_path = tmp_path / "db_as_directory"
    dir_path.mkdir()

    dir_repo = SQLiteMemoryRepository(dir_path)
    with pytest.raises(MemoryStorageError, match="directory"):
        dir_repo.initialize()
    assert dir_repo.health_check() is False
    dir_repo.close()

    # 3. Parent path is actually a file (cannot create directory).
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")

    inaccessible_repo = SQLiteMemoryRepository(blocking_file / "leon.db")
    with pytest.raises(MemoryStorageError):
        inaccessible_repo.initialize()
    inaccessible_repo.close()
