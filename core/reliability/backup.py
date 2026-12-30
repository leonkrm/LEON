from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import uuid


from core.security.permissions import (
    ensure_private_directory,
    ensure_private_file,
)


class BackupError(RuntimeError):
    """Base error for LEON database backup and recovery operations."""


class BackupNotFoundError(BackupError):
    """Raised when a requested backup ID does not exist."""


class BackupIntegrityError(BackupError):
    """Raised when a database or backup fails checksum or SQLite integrity verification."""


_SAFE_BACKUP_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$")


@dataclass(frozen=True)
class DatabaseIntegrityReport:
    path: str
    exists: bool
    healthy: bool
    detail: str


@dataclass(frozen=True)
class BackupFileRecord:
    name: str
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class BackupManifest:
    backup_id: str
    created_at: str
    files: tuple[BackupFileRecord, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_database_integrity(db_path: str | Path) -> DatabaseIntegrityReport:
    """Safely verify a SQLite database with PRAGMA integrity_check."""
    raw = str(db_path).strip()
    if raw == ":memory:":
        return DatabaseIntegrityReport(
            path=":memory:",
            exists=True,
            healthy=True,
            detail="in-memory database",
        )

    path = Path(raw)
    if not path.exists():
        return DatabaseIntegrityReport(
            path=str(path),
            exists=False,
            healthy=False,
            detail="database file does not exist",
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        messages = [str(row[0]) for row in rows if row]
        if messages == ["ok"]:
            return DatabaseIntegrityReport(
                path=str(path),
                exists=True,
                healthy=True,
                detail="ok",
            )
        return DatabaseIntegrityReport(
            path=str(path),
            exists=True,
            healthy=False,
            detail="; ".join(messages) or "integrity check failed",
        )
    except sqlite3.DatabaseError as error:
        return DatabaseIntegrityReport(
            path=str(path),
            exists=True,
            healthy=False,
            detail=str(error),
        )
    finally:
        if conn is not None:
            conn.close()


class DatabaseBackupManager:
    """Consistent online SQLite backup, SHA-256 verification, and atomic recovery."""

    def __init__(self, backup_dir: str | Path) -> None:
        self.backup_dir = Path(backup_dir)

    def _resolve_backup_folder(self, backup_id: str) -> Path:
        cleaned = backup_id.strip()
        if not _SAFE_BACKUP_ID_RE.match(cleaned) or ".." in cleaned:
            raise BackupError(f"Invalid backup_id '{backup_id}'")
        folder = (self.backup_dir / cleaned).resolve()
        root = self.backup_dir.resolve()
        if not folder.is_relative_to(root):
            raise BackupError(f"Backup path escape attempt rejected: '{backup_id}'")
        return folder

    def create_backup(
        self,
        databases: dict[str, str | Path],
        *,
        label: str | None = None,
    ) -> BackupManifest:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.backup_dir, 0o700)
        except OSError:
            pass

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = uuid.uuid4().hex[:8]
        if label:
            safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())[:32]
            backup_id = f"{timestamp}_{safe_label}_{suffix}"
        else:
            backup_id = f"{timestamp}_{suffix}"

        folder = self._resolve_backup_folder(backup_id)
        folder.mkdir(parents=True, exist_ok=False)
        try:
            os.chmod(folder, 0o700)
        except OSError:
            pass

        records: list[BackupFileRecord] = []
        try:
            for name, raw_path in databases.items():
                if str(raw_path).strip() == ":memory:":
                    continue
                src_path = Path(raw_path)
                if not src_path.exists():
                    continue

                report = check_database_integrity(src_path)
                if not report.healthy:
                    raise BackupIntegrityError(
                        f"Refusing to back up corrupted database '{name}': {report.detail}"
                    )

                safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()) or "db"
                filename = f"{safe_name}.db"
                dst_path = folder / filename

                src_conn = sqlite3.connect(str(src_path), timeout=10.0)
                dst_conn = sqlite3.connect(str(dst_path), timeout=10.0)
                try:
                    src_conn.backup(dst_conn)
                    dst_conn.commit()
                finally:
                    dst_conn.close()
                    src_conn.close()

                try:
                    os.chmod(dst_path, 0o600)
                except OSError:
                    pass

                dst_report = check_database_integrity(dst_path)
                if not dst_report.healthy:
                    raise BackupIntegrityError(
                        f"Backup copy for '{name}' failed integrity check: {dst_report.detail}"
                    )

                records.append(
                    BackupFileRecord(
                        name=name,
                        filename=filename,
                        size_bytes=dst_path.stat().st_size,
                        sha256=_sha256_file(dst_path),
                    )
                )

            if not records:
                raise BackupError("No on-disk databases found to back up")

            manifest = BackupManifest(
                backup_id=backup_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                files=tuple(records),
            )
            manifest_path = folder / "manifest.json"
            manifest_payload = {
                "backup_id": manifest.backup_id,
                "created_at": manifest.created_at,
                "files": [
                    {
                        "name": rec.name,
                        "filename": rec.filename,
                        "size_bytes": rec.size_bytes,
                        "sha256": rec.sha256,
                    }
                    for rec in manifest.files
                ],
            }
            manifest_path.write_text(
                json.dumps(manifest_payload, indent=2),
                encoding="utf-8",
            )
            try:
                os.chmod(manifest_path, 0o600)
            except OSError:
                pass
            return manifest
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def load_manifest(self, backup_id: str) -> BackupManifest:
        folder = self._resolve_backup_folder(backup_id)
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            raise BackupNotFoundError(f"Backup '{backup_id}' not found")
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = tuple(
                BackupFileRecord(
                    name=str(item["name"]),
                    filename=str(item["filename"]),
                    size_bytes=int(item["size_bytes"]),
                    sha256=str(item["sha256"]),
                )
                for item in raw["files"]
            )
            return BackupManifest(
                backup_id=str(raw["backup_id"]),
                created_at=str(raw["created_at"]),
                files=files,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise BackupIntegrityError(
                f"Corrupted backup manifest for '{backup_id}': {error}"
            ) from error

    def list_backups(self) -> list[BackupManifest]:
        if not self.backup_dir.exists():
            return []
        manifests: list[BackupManifest] = []
        for entry in sorted(self.backup_dir.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "manifest.json").exists():
                try:
                    manifests.append(self.load_manifest(entry.name))
                except BackupError:
                    continue
        return manifests

    def verify_backup(self, backup_id: str) -> BackupManifest:
        manifest = self.load_manifest(backup_id)
        folder = self._resolve_backup_folder(backup_id)

        for rec in manifest.files:
            file_path = folder / rec.filename
            if not file_path.exists():
                raise BackupIntegrityError(
                    f"Backup '{backup_id}' is missing file '{rec.filename}'"
                )
            actual_sha = _sha256_file(file_path)
            if actual_sha != rec.sha256:
                raise BackupIntegrityError(
                    f"Checksum mismatch for '{rec.filename}' in backup '{backup_id}'"
                )
            report = check_database_integrity(file_path)
            if not report.healthy:
                raise BackupIntegrityError(
                    f"SQLite integrity check failed for '{rec.filename}': {report.detail}"
                )
        return manifest

    def restore_backup(
        self,
        backup_id: str,
        targets: dict[str, str | Path],
        *,
        quarantine_existing: bool = True,
    ) -> dict[str, object]:
        """Verify checksums & SQLite integrity, quarantine old files, and atomically restore."""
        manifest = self.verify_backup(backup_id)
        folder = self._resolve_backup_folder(backup_id)

        restored: list[str] = []
        quarantined: dict[str, str] = {}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        for rec in manifest.files:
            if rec.name not in targets:
                continue
            target_raw = str(targets[rec.name]).strip()
            if target_raw == ":memory:":
                continue

            target_path = Path(target_raw)
            ensure_private_directory(target_path.parent, mode=0o700)
            source_file = folder / rec.filename

            tmp_target = target_path.parent / f".{target_path.name}.restore_{uuid.uuid4().hex[:6]}.tmp"
            shutil.copy2(source_file, tmp_target)
            ensure_private_file(tmp_target, mode=0o600)

            staged_report = check_database_integrity(tmp_target)
            if not staged_report.healthy:
                tmp_target.unlink(missing_ok=True)
                raise BackupIntegrityError(
                    f"Staged restore file for '{rec.name}' failed integrity check"
                )

            if target_path.exists() and quarantine_existing:
                quarantine_path = (
                    target_path.parent / f"{target_path.name}.pre_restore_{stamp}.bak"
                )
                shutil.copy2(target_path, quarantine_path)
                ensure_private_file(quarantine_path, mode=0o600)
                quarantined[rec.name] = str(quarantine_path)

            # Clean stale SQLite WAL/SHM sidecars before atomic swap
            for sidecar_suffix in ("-wal", "-shm"):
                sidecar = Path(f"{target_path}{sidecar_suffix}")
                if sidecar.exists():
                    sidecar.unlink(missing_ok=True)

            os.replace(tmp_target, target_path)
            ensure_private_file(target_path, mode=0o600)
            restored.append(rec.name)

        return {
            "backup_id": backup_id,
            "restored": restored,
            "quarantined": quarantined,
        }
