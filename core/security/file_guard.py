from pathlib import Path


class FileAccessDeniedError(PermissionError):
    """Raised when a requested local file path violates LEON file safety policy."""


_BLOCKED_SYSTEM_ROOTS: tuple[Path, ...] = (
    Path("/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/root"),
    Path("/boot"),
    Path("/run/secrets"),
)

_BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        ".git",
        "secrets",
        ".password-store",
    }
)

_BLOCKED_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "shadow",
        "passwd",
        "gshadow",
        "sudoers",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "known_hosts",
        "credentials",
        "credentials.json",
        ".netrc",
        ".bash_history",
        ".zsh_history",
    }
)

_BLOCKED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".key",
        ".pem",
        ".p12",
        ".pfx",
        ".kdbx",
        ".jks",
    }
)


class SafeLocalFileGuard:
    """Validates user-supplied file paths for Knowledge/Vision ingestion.

    Resolves symlinks before checking so a symlink pointing to `/etc/passwd`,
    `~/.ssh/id_rsa`, or `.env` cannot bypass restrictions.
    """

    def __init__(
        self,
        *,
        allowed_roots: tuple[Path, ...] | None = None,
    ) -> None:
        self.allowed_roots = (
            tuple(Path(p).resolve() for p in allowed_roots)
            if allowed_roots
            else None
        )

    def validate_read_path(self, raw_path: str | Path) -> Path:
        raw_str = str(raw_path).strip()
        if not raw_str:
            raise FileAccessDeniedError("File path cannot be empty")
        if "\x00" in raw_str:
            raise FileAccessDeniedError("Null bytes in file path are forbidden")

        candidate = Path(raw_str).expanduser()
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as error:
            raise FileAccessDeniedError(f"Invalid file path: {error}") from error

        # 1. Block sensitive OS system paths
        for blocked_root in _BLOCKED_SYSTEM_ROOTS:
            if resolved == blocked_root or resolved.is_relative_to(blocked_root):
                raise FileAccessDeniedError(
                    f"Access to protected system path '{blocked_root}' is forbidden"
                )

        # 2. Block sensitive directory segments anywhere in resolved path
        lower_parts = {part.lower() for part in resolved.parts}
        blocked_dir_hit = lower_parts & _BLOCKED_DIR_NAMES
        if blocked_dir_hit:
            raise FileAccessDeniedError(
                f"Access to protected directory '{sorted(blocked_dir_hit)[0]}' is forbidden"
            )

        # 3. Block sensitive filenames & key/secret extensions
        name_lower = resolved.name.lower()
        if (
            name_lower in _BLOCKED_FILENAMES
            or name_lower.startswith(".env.")
            or resolved.suffix.lower() in _BLOCKED_SUFFIXES
        ):
            raise FileAccessDeniedError(
                f"Access to sensitive file '{resolved.name}' is forbidden"
            )

        # 4. Optional strict root allowlist (when configured by operator)
        if self.allowed_roots is not None:
            if not any(
                resolved.is_relative_to(root) for root in self.allowed_roots
            ):
                raise FileAccessDeniedError(
                    "File path is outside the configured allowed directories"
                )

        return resolved
