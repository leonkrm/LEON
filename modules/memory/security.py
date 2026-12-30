import re

from modules.memory.exceptions import SecretDetectedError


REDACTED_PLACEHOLDER = "[REDACTED_SECRET]"

_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "openai_or_anthropic_key",
        re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "github_pat",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}\b", re.IGNORECASE),
    ),
    (
        "credential_uri",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?)://"
            r"[^/\s:@]+:[^/\s@]+@[^\s]+",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_secret_assignment",
        re.compile(
            r"(?i)(?:\b(?:api[_ -]?key|secret[_ -]?key|access[_ -]?token|"
            r"refresh[_ -]?token|auth[_ -]?token|client[_ -]?secret|"
            r"private[_ -]?key|password|passwd|pwd)\b|пароль|токен|секрет)"
            r"\s*(?:=|:|is|это)?\s*['\"]?([A-Za-z0-9._~+/=@#$%^&*!-]{8,})['\"]?",
        ),
    ),
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(?:password|passwd|pwd|secret|token|api[_-]?key|private[_-]?key|credential)"
)


def detect_secret_kind(text: str) -> str | None:
    """Return the matched secret category if plaintext secret material is detected."""
    if not text:
        return None

    for kind, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(text):
            return kind

    return None


def is_sensitive_key(key: str) -> bool:
    """Check whether a preference/metadata key name implies secret storage."""
    return bool(_SENSITIVE_KEY_PATTERN.search(key))


def assert_no_secrets(text: str, *, field_name: str = "content") -> None:
    """Raise SecretDetectedError if plaintext secret material is present."""
    kind = detect_secret_kind(text)
    if kind is not None:
        raise SecretDetectedError(
            f"Plaintext secret ({kind}) is not allowed in {field_name}"
        )


def assert_safe_key_value(key: str, value: str) -> None:
    """Reject both secret-like keys and plaintext secrets in values."""
    if is_sensitive_key(key):
        raise SecretDetectedError(
            f"Storing secret-like key '{key}' in plaintext database is not allowed"
        )
    assert_no_secrets(value, field_name=f"value for '{key}'")


def redact_secrets(text: str) -> str:
    """Replace detected plaintext secrets with a placeholder before storing history."""
    redacted = text
    for kind, pattern in _SECRET_VALUE_PATTERNS:
        if kind == "explicit_secret_assignment":
            redacted = pattern.sub(
                lambda match: match.group(0).replace(
                    match.group(1),
                    REDACTED_PLACEHOLDER,
                ),
                redacted,
            )
        else:
            redacted = pattern.sub(REDACTED_PLACEHOLDER, redacted)
    return redacted
