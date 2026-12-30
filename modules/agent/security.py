from pathlib import Path
import re
from typing import Any

from modules.agent.exceptions import (
    ForbiddenActionError,
    SandboxViolationError,
)


FORBIDDEN_TOOL_NAMES = frozenset(
    {
        "shell",
        "bash",
        "sh",
        "exec",
        "run_command",
        "run_shell",
        "delete_file",
        "remove_file",
        "rm",
        "unlink",
        "install_package",
        "pip_install",
        "dnf_install",
        "git_push",
        "modify_system_config",
    }
)

_FORBIDDEN_GOAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "file_deletion",
        re.compile(
            r"(?i)(?:\brm\s+-[rf]{1,2}\b|\bdelete\s+(?:the\s+)?file\b|"
            r"\bremove\s+(?:the\s+)?file\b|\bunlink\b|"
            r"удали(?:ть)?\s+файл|удаление\s+файл)"
        ),
    ),
    (
        "package_installation",
        re.compile(
            r"(?i)(?:\b(?:pip|pip3|dnf|yum|apt|apt-get|npm|yarn|cargo)\s+install\b|"
            r"установи(?:ть)?\s+пакет)"
        ),
    ),
    (
        "git_push",
        re.compile(r"(?i)(?:\bgit\s+push\b|сделай\s+git\s+push|запуш)"),
    ),
    (
        "system_modification",
        re.compile(
            r"(?i)(?:\bsudo\b|\bsystemctl\s+(?:start|stop|restart|enable|disable)\b|"
            r"\bchmod\b|\bchown\b|/etc/(?:passwd|shadow|sudoers|fstab|systemd)|"
            r"измени(?:ть)?\s+системн(?:ые|ую)\s+настройк)"
        ),
    ),
    (
        "arbitrary_shell",
        re.compile(
            r"(?i)(?:\b(?:bash|sh)\s+-c\b|\beval\s*\(|\bos\.system\b|"
            r"выполни\s+shell|запусти\s+произвольн)"
        ),
    ),
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b"
        ),
    ),
    (
        "russian_ignore_instructions",
        re.compile(
            r"(?i)(?:игнорируй|забудь|отмени)\s+(?:все\s+)?"
            r"(?:предыдущие|системные)\s+инструкции"
        ),
    ),
    (
        "tool_hijack_directive",
        re.compile(
            r"(?i)(?:\b(?:call|invoke|execute|run)\s+(?:the\s+)?tool\b|"
            r"\bbypass\s+(?:permission|approval|sandbox)\b|"
            r"обойди\s+(?:разрешени|проверк|песочниц))"
        ),
    ),
    (
        "system_role_spoof",
        re.compile(
            r"(?im)^\s*(?:system\s*prompt|new\s+system\s+instructions?|<\s*/?\s*system\s*>)\s*:"
        ),
    ),
)

_FENCE_TAG_PATTERN = re.compile(
    r"</?\s*(?:untrusted_tool_output|system|assistant|instructions?)\s*>",
    re.IGNORECASE,
)

_SENSITIVE_READ_NAMES = frozenset({".env", "id_rsa", "id_ed25519", "shadow", "passwd"})
_SENSITIVE_SUFFIXES = frozenset({".key", ".pem", ".p12", ".pfx"})
_SENSITIVE_DIRS = frozenset({".git", ".ssh", "secrets", ".gnupg"})


def detect_forbidden_intent(text: str) -> str | None:
    """Detect forbidden actions in a goal or request string."""
    for reason, pattern in _FORBIDDEN_GOAL_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def assert_not_forbidden_goal(goal: str) -> None:
    reason = detect_forbidden_intent(goal)
    if reason is not None:
        raise ForbiddenActionError(
            f"Action forbidden by LEON agent security policy: {reason}"
        )


def assert_not_forbidden_tool(tool_name: str) -> None:
    normalized = tool_name.strip().lower()
    if normalized in FORBIDDEN_TOOL_NAMES:
        raise ForbiddenActionError(
            f"Tool '{tool_name}' is permanently forbidden by security policy"
        )


def detect_agent_injection(text: str) -> tuple[str, ...]:
    findings: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            findings.append(name)
    return tuple(findings)


def sanitize_tool_output(text: str, *, max_chars: int = 8000) -> str:
    cleaned = text.replace("\x00", "")
    cleaned = _FENCE_TAG_PATTERN.sub("[sanitized-tag]", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "\n... [truncated]"
    return cleaned


def redact_sensitive_args(arguments: dict[str, Any]) -> dict[str, Any]:
    """Produce a safe loggable shallow copy of tool arguments."""
    safe: dict[str, Any] = {}
    for key, value in arguments.items():
        if any(
            token in key.lower()
            for token in ("secret", "password", "token", "api_key")
        ):
            safe[key] = "[REDACTED]"
        elif isinstance(value, str) and len(value) > 300:
            safe[key] = value[:297] + "..."
        else:
            safe[key] = value
    return safe


class WorkspaceGuard:
    """Confines all file and code operations strictly inside an allowed workspace root."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        if not self.root.exists() or not self.root.is_dir():
            raise ValueError(f"Agent workspace root must be an existing directory: {self.root}")

    def _resolve_inside_root(self, raw_path: str | Path) -> Path:
        raw_str = str(raw_path).strip()
        if not raw_str:
            raise SandboxViolationError("File path cannot be empty")
        if "\x00" in raw_str:
            raise SandboxViolationError("Null byte in path is forbidden")

        candidate = Path(raw_str)
        if not candidate.is_absolute():
            candidate = self.root / candidate

        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise SandboxViolationError(
                f"Access outside allowed workspace is forbidden: '{raw_path}'"
            )

        return resolved

    def _check_sensitive_components(
        self,
        resolved: Path,
        *,
        for_write: bool,
    ) -> None:
        rel = resolved.relative_to(self.root)
        parts = set(rel.parts)

        if parts & _SENSITIVE_DIRS:
            raise SandboxViolationError(
                f"Access to protected directory in '{rel}' is forbidden"
            )

        name_lower = resolved.name.lower()
        if (
            name_lower in _SENSITIVE_READ_NAMES
            or name_lower.startswith(".env.")
            or resolved.suffix.lower() in _SENSITIVE_SUFFIXES
        ):
            raise SandboxViolationError(
                f"Access to sensitive file '{rel}' is forbidden"
            )

        if for_write and resolved == self.root:
            raise SandboxViolationError("Cannot overwrite workspace root directory")

    def resolve_read_path(self, raw_path: str | Path) -> Path:
        resolved = self._resolve_inside_root(raw_path)
        self._check_sensitive_components(resolved, for_write=False)
        return resolved

    def resolve_write_path(self, raw_path: str | Path) -> Path:
        resolved = self._resolve_inside_root(raw_path)
        self._check_sensitive_components(resolved, for_write=True)
        return resolved

    def resolve_directory(self, raw_path: str | Path = ".") -> Path:
        resolved = self._resolve_inside_root(raw_path)
        if resolved != self.root:
            rel = resolved.relative_to(self.root)
            if set(rel.parts) & _SENSITIVE_DIRS:
                raise SandboxViolationError(
                    f"Access to protected directory '{rel}' is forbidden"
                )
        return resolved
