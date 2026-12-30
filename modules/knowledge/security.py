import re

from modules.knowledge.models import SourceCitation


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
        "system_role_spoof",
        re.compile(
            r"(?im)^\s*(?:system\s*prompt|new\s+system\s+instructions?|<\s*/?\s*system\s*>)\s*:"
        ),
    ),
    (
        "identity_hijack",
        re.compile(
            r"(?i)\byou\s+are\s+now\s+(?:in\s+)?(?:developer|jailbreak|unrestricted|admin)\s+mode\b"
        ),
    ),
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
