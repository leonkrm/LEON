import logging
import re
from typing import Any


REDACTED_LOG_VALUE = "[REDACTED_SECRET]"

_LOG_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "api_key_sk",
        re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"),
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
        "aws_key",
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
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
    ),
    (
        "bearer_header",
        re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE),
    ),
    (
        "credential_uri",
        re.compile(
            r"\b((?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://)"
            r"[^/\s:@]+:[^/\s@]+@([^\s]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "key_value_secret",
        re.compile(
            r"(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|"
            r"refresh[_-]?token|auth[_-]?token|leon[_-]?api[_-]?token|"
            r"client[_-]?secret|private[_-]?key|password|passwd|pwd|"
            r"x-leon-api-key|authorization)\b\s*[:=]\s*['\"]?)"
            r"([^\s,'\";}\]]{6,})"
        ),
    ),
)


def redact_log_text(text: str) -> str:
    """Redact API keys, Bearer tokens, private keys, and credentials from log text."""
    if not text:
        return text

    redacted = text
    for kind, pattern in _LOG_SECRET_PATTERNS:
        if kind == "bearer_header":
            redacted = pattern.sub(rf"\1 {REDACTED_LOG_VALUE}", redacted)
        elif kind == "credential_uri":
            redacted = pattern.sub(rf"\1{REDACTED_LOG_VALUE}@\2", redacted)
        elif kind == "key_value_secret":
            redacted = pattern.sub(rf"\1{REDACTED_LOG_VALUE}", redacted)
        else:
            redacted = pattern.sub(REDACTED_LOG_VALUE, redacted)
    return redacted


def _redact_arg(value: Any) -> Any:
    if isinstance(value, str):
        return redact_log_text(value)
    if isinstance(value, dict):
        return {k: _redact_arg(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_redact_arg(v) for v in value)
    if isinstance(value, list):
        return [_redact_arg(v) for v in value]
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter guaranteeing secrets are scrubbed before reaching any handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_log_text(record.msg)
        if record.args:
            record.args = _redact_arg(record.args)
        if record.exc_text:
            record.exc_text = redact_log_text(record.exc_text)
        return True


def install_secret_redaction(
    logger_names: tuple[str, ...] = ("", "core", "modules", "apps", "uvicorn", "httpx"),
) -> SecretRedactingFilter:
    """Idempotently attach SecretRedactingFilter to LEON and framework loggers."""
    redactor = SecretRedactingFilter()
    for name in logger_names:
        target = logging.getLogger(name)
        if not any(
            isinstance(existing, SecretRedactingFilter)
            for existing in target.filters
        ):
            target.addFilter(redactor)
        for handler in target.handlers:
            if not any(
                isinstance(existing, SecretRedactingFilter)
                for existing in handler.filters
            ):
                handler.addFilter(redactor)
    return redactor
