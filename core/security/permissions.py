import os
from pathlib import Path
import stat


def _is_safe_private_dir_target(directory: Path) -> bool:
    """Return True only when directory is owned by current user and safe to chmod 0700."""
    try:
        resolved = directory.resolve()
        st = resolved.stat()
    except OSError:
        return False

    if not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    # Never tighten shared sticky temp roots (e.g. /tmp) or user's home root
    if st.st_mode & stat.S_ISVTX:
        return False
    if resolved in {Path("/"), Path("/tmp").resolve(), Path.home().resolve()}:
        return False
    return True


def ensure_private_directory(directory: str | Path, *, mode: int = 0o700) -> bool:
    """Create directory if needed and enforce owner-only permissions when safe."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    if not _is_safe_private_dir_target(path):
        return False
    try:
        os.chmod(path, mode)
        return True
    except OSError:
        return False


def ensure_private_file(file_path: str | Path, *, mode: int = 0o600) -> bool:
    """Enforce owner-only permissions on an existing regular file owned by current user."""
    path = Path(file_path)
    try:
        st = path.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    try:
        os.chmod(path, mode)
        return True
    except OSError:
        return False


def ensure_sqlite_permissions(db_path: str | Path) -> None:
    """Enforce 0700 on private DB directory and 0600 on SQLite DB + WAL/SHM files."""
    raw = str(db_path).strip()
    if not raw or raw == ":memory:":
        return
    path = Path(raw)
    ensure_private_directory(path.parent, mode=0o700)
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        if candidate.exists():
            ensure_private_file(candidate, mode=0o600)


def audit_private_file_permissions(file_path: str | Path) -> str | None:
    """Return a safe warning string if file has group/other permissions; never reads content."""
    path = Path(file_path)
    try:
        st = path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    perms = stat.S_IMODE(st.st_mode)
    if perms & 0o077:
        return (
            f"Configuration file '{path.name}' has overly permissive mode "
            f"0{perms:03o}; recommended mode is 0600 (chmod 600 {path.name})"
        )
    return None
