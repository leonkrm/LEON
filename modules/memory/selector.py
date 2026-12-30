import re

from modules.memory.models import MemoryCandidate
from modules.memory.security import detect_secret_kind


_MAX_CANDIDATE_CHARS = 500

_SELECTION_RULES: tuple[tuple[str, int, str, re.Pattern[str]], ...] = (
    (
        "note",
        4,
        "explicit_remember_request",
        re.compile(
            r"(?i)(?:^|\b)(?:запомни(?:\s*,?\s*что)?|remember(?:\s+that)?)\s+(.{6,})"
        ),
    ),
    (
        "fact",
        4,
        "user_identity_statement",
        re.compile(
            r"(?i)(?:^|\b)(?:меня\s+зовут|my\s+name\s+is)\s+([^\n.!?]{2,80})"
        ),
    ),
    (
        "preference",
        4,
        "user_preference_statement",
        re.compile(
            r"(?i)(?:^|\b)(?:я\s+предпочитаю|мне\s+нравится|i\s+prefer|please\s+always)\s+([^\n.!?]{4,200})"
        ),
    ),
    (
        "project",
        3,
        "active_project_statement",
        re.compile(
            r"(?i)(?:^|\b)(?:я\s+работаю\s+над|мой\s+проект|i\s+am\s+working\s+on|my\s+project\s+is)\s+([^\n.!?]{4,200})"
        ),
    ),
    (
        "goal",
        3,
        "user_goal_statement",
        re.compile(
            r"(?i)(?:^|\b)(?:моя\s+цель|my\s+goal\s+is)\s+([^\n.!?]{4,200})"
        ),
    ),
)


class MemorySelector:
    """Deterministic selector for high-signal long-term memory candidates.

    Never writes to storage on its own; callers must enforce user consent
    and explicit confirmation policies.
    """

    def select_candidates(self, text: str) -> list[MemoryCandidate]:
        cleaned = " ".join(text.strip().split())
        if len(cleaned) < 8:
            return []

        # Ignore pure questions and messages containing plaintext secrets.
        if cleaned.endswith("?") and not re.match(
            r"(?i)^(?:запомни|remember)\b",
            cleaned,
        ):
            return []

        if detect_secret_kind(cleaned) is not None:
            return []

        candidates: list[MemoryCandidate] = []
        seen_contents: set[str] = set()

        for category, importance, reason, pattern in _SELECTION_RULES:
            match = pattern.search(cleaned)
            if match is None:
                continue

            if reason == "explicit_remember_request":
                candidate_text = match.group(1).strip(" .,:;")
            else:
                candidate_text = match.group(0).strip(" .,:;")

            if len(candidate_text) < 4:
                continue

            if len(candidate_text) > _MAX_CANDIDATE_CHARS:
                candidate_text = candidate_text[:_MAX_CANDIDATE_CHARS].rstrip()

            normalized = candidate_text.casefold()
            if normalized in seen_contents:
                continue

            seen_contents.add(normalized)
            candidates.append(
                MemoryCandidate(
                    category=category,
                    content=candidate_text,
                    importance=importance,
                    reason=reason,
                    tags=(category, reason),
                )
            )

        return candidates
