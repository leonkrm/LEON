from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3

from modules.memory.exceptions import MemoryMigrationError
from modules.memory.models import format_timestamp, utc_now


DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_FILE_PATTERN = re.compile(r"^(\d+)_([a-z0-9_]+)\.sql$")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


def discover_migrations(
    migrations_dir: Path | None = None,
) -> list[Migration]:
    directory = migrations_dir or DEFAULT_MIGRATIONS_DIR
    if not directory.exists() or not directory.is_dir():
        raise MemoryMigrationError(
            f"Migrations directory not found: {directory}"
        )

    migrations: list[Migration] = []
    seen_versions: set[int] = set()

    for entry in sorted(directory.iterdir()):
        if not entry.is_file() or entry.suffix != ".sql":
            continue

        match = _MIGRATION_FILE_PATTERN.match(entry.name)
        if match is None:
            raise MemoryMigrationError(
                f"Invalid migration filename: {entry.name}"
            )

        version = int(match.group(1))
        name = match.group(2)
        if version in seen_versions:
            raise MemoryMigrationError(
                f"Duplicate migration version: {version}"
            )

        seen_versions.add(version)
        migrations.append(
            Migration(
                version=version,
                name=name,
                sql=entry.read_text(encoding="utf-8"),
            )
        )

    migrations.sort(key=lambda item: item.version)
    return migrations


def _split_sql_statements(sql: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []

    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buffer.append(line)
        joined = "\n".join(buffer)
        if sqlite3.complete_statement(joined):
            statements.append(joined.strip())
            buffer.clear()

    leftover = "\n".join(buffer).strip()
    if leftover:
        statements.append(leftover)

    return statements


class SQLiteMigrationRunner:
    """Applies versioned SQL migrations transactionally and idempotently."""

    def __init__(self, migrations_dir: Path | None = None) -> None:
        self.migrations_dir = migrations_dir or DEFAULT_MIGRATIONS_DIR

    def _ensure_migrations_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )

    def get_applied_versions(self, conn: sqlite3.Connection) -> list[int]:
        try:
            self._ensure_migrations_table(conn)
            rows = conn.execute(
                "SELECT version FROM schema_migrations ORDER BY version ASC"
            ).fetchall()
            return [int(row[0]) for row in rows]
        except sqlite3.Error as error:
            raise MemoryMigrationError(
                f"Failed to read applied migrations: {error}"
            ) from error

    def get_current_version(self, conn: sqlite3.Connection) -> int:
        versions = self.get_applied_versions(conn)
        return versions[-1] if versions else 0

    def apply(
        self,
        conn: sqlite3.Connection,
        *,
        target_version: int | None = None,
    ) -> list[int]:
        migrations = discover_migrations(self.migrations_dir)
        applied_versions = set(self.get_applied_versions(conn))
        newly_applied: list[int] = []

        for migration in migrations:
            if target_version is not None and migration.version > target_version:
                break
            if migration.version in applied_versions:
                continue

            statements = _split_sql_statements(migration.sql)
            applied_at = format_timestamp(utc_now())

            try:
                conn.execute("BEGIN")
                for statement in statements:
                    conn.execute(statement)
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (migration.version, migration.name, applied_at),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MemoryMigrationError(
                    f"Migration {migration.version:03d}_{migration.name} failed: {error}"
                ) from error

            newly_applied.append(migration.version)

        return newly_applied
