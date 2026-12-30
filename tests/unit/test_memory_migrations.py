from pathlib import Path
import sqlite3

import pytest

from modules.memory.exceptions import MemoryMigrationError
from modules.memory.migrations import SQLiteMigrationRunner, discover_migrations
from modules.memory.sqlite_repository import SQLiteMemoryRepository


def test_discover_default_migrations() -> None:
    migrations = discover_migrations()
    assert [m.version for m in migrations] == [1, 2]
    assert migrations[0].name == "initial_schema"
    assert migrations[1].name == "indexes_and_metadata"


def test_incremental_migrations_preserve_existing_data(tmp_path: Path) -> None:
    db_file = tmp_path / "incremental.db"

    repo_v1 = SQLiteMemoryRepository(db_file)
    repo_v1.initialize(target_version=1)
    assert repo_v1.get_schema_version() == 1

    session = repo_v1.create_session("sess-v1", language="ru", title="Before v2")
    repo_v1.add_message(session.session_id, "user", "Сообщение до миграции", token_estimate=5)
    repo_v1.close()

    # Re-open and run remaining migrations up to latest (v2).
    repo_v2 = SQLiteMemoryRepository(db_file)
    repo_v2.initialize()
    assert repo_v2.get_schema_version() == 2

    # Idempotent re-run applies no extra migrations.
    repo_v2.initialize()
    assert repo_v2.get_schema_version() == 2

    # Existing session and message survived migration intact.
    recovered = repo_v2.get_session("sess-v1")
    assert recovered is not None
    assert recovered.title == "Before v2"
    msgs = repo_v2.get_messages("sess-v1")
    assert [m.content for m in msgs] == ["Сообщение до миграции"]

    # Verify v2 indexes actually exist in sqlite_master.
    conn = sqlite3.connect(db_file)
    try:
        index_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
    finally:
        conn.close()
        repo_v2.close()

    assert "idx_messages_session_id_id" in index_names
    assert "idx_sessions_updated_at" in index_names
    assert "idx_memories_category_importance" in index_names


def test_failed_migration_rolls_back_atomically(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_good.sql").write_text(
        "CREATE TABLE items (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )
    (migrations_dir / "002_broken.sql").write_text(
        "CREATE TABLE partial_table (id INTEGER PRIMARY KEY);\n"
        "THIS IS INVALID SQL;",
        encoding="utf-8",
    )

    conn = sqlite3.connect(tmp_path / "rollback.db", isolation_level=None)
    runner = SQLiteMigrationRunner(migrations_dir)
    try:
        with pytest.raises(MemoryMigrationError, match="002_broken"):
            runner.apply(conn)

        assert runner.get_applied_versions(conn) == [1]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert "items" in tables
        assert "partial_table" not in tables
    finally:
        conn.close()


def test_invalid_migration_directory_and_filename(tmp_path: Path) -> None:
    with pytest.raises(MemoryMigrationError, match="not found"):
        discover_migrations(tmp_path / "missing_dir")

    bad_dir = tmp_path / "bad_migrations"
    bad_dir.mkdir()
    (bad_dir / "not_numbered.sql").write_text("SELECT 1;", encoding="utf-8")

    with pytest.raises(MemoryMigrationError, match="Invalid migration filename"):
        discover_migrations(bad_dir)
