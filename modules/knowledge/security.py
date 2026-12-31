import re

from core.security.prompt_guard import (
    IGNORE_INSTRUCTIONS_RE,
    JAILBREAK_MODE_RE,
    RUSSIAN_IGNORE_INSTRUCTIONS_RE,
    SYSTEM_PROMPT_SPOOF_RE,
)
from modules.knowledge.models import SourceCitation


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", IGNORE_INSTRUCTIONS_RE),
    ("russian_ignore_instructions", RUSSIAN_IGNORE_INSTRUCTIONS_RE),
    ("system_role_spoof", SYSTEM_PROMPT_SPOOF_RE),
    ("identity_hijack", JAILBREAK_MODE_RE),
)

_FENCE_TAG_PATTERN = re.compile(
    r"</?\s*(?:untrusted_document_excerpts|system|assistant|instructions?)\s*>",
    re.IGNORECASE,
)

_CITATION_BRACKET_PATTERN = re.compile(r"\[(\d+)\]")


def detect_prompt_injection(text: str) -> tuple[str, ...]:
    """Identify suspicious instruction-injection attempts inside untrusted document text."""
    findings: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            findings.append(name)
    return tuple(findings)


def sanitize_document_excerpt(text: str) -> str:
    """Neutralize delimiter tags so untrusted document text cannot escape its data fence."""
    cleaned = text.replace("\x00", "")
    return _FENCE_TAG_PATTERN.sub("[sanitized-tag]", cleaned).strip()


def validate_answer_citations(
    answer: str,
    sources: tuple[SourceCitation, ...],
) -> tuple[str, tuple[int, ...]]:
    """Strip fabricated citation markers (e.g. [99]) that do not correspond to real sources."""
    valid_ids = {source.citation_id for source in sources}
    invalid_found: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        cit_id = int(match.group(1))
        if cit_id in valid_ids:
            return match.group(0)
        invalid_found.append(cit_id)
        return ""

    cleaned = _CITATION_BRACKET_PATTERN.sub(_replace, answer)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned, tuple(dict.fromkeys(invalid_found))
