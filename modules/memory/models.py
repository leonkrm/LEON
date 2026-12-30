from dataclasses import dataclass
from datetime import datetime, timezone


VALID_MESSAGE_ROLES = frozenset({"user", "assistant"})
VALID_MEMORY_CATEGORIES = frozenset(
    {"fact", "preference", "project", "goal", "note"}
)
VALID_PREFERENCE_TYPES = frozenset({"str", "bool", "int", "float", "json"})

CONSENT_ALLOW_LONG_TERM_KEY = "memory.consent.allow_long_term_memory"
CONSENT_ALLOW_AUTO_EXTRACT_KEY = "memory.consent.allow_auto_extraction"
CONSENT_REQUIRE_CONFIRMATION_KEY = "memory.consent.require_explicit_confirmation"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_timestamp(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def estimate_tokens(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    language: str
    created_at: datetime
    updated_at: datetime
    title: str | None = None


@dataclass(frozen=True)
class MessageRecord:
    id: int | None
    session_id: str
    role: str
    content: str
    created_at: datetime
    token_estimate: int = 0


@dataclass(frozen=True)
class UserPreference:
    key: str
    value: str
    value_type: str
    updated_at: datetime


@dataclass(frozen=True)
class MemoryConsentSettings:
    allow_long_term_memory: bool = True
    allow_auto_extraction: bool = False
    require_explicit_confirmation: bool = True
    updated_at: datetime | None = None


@dataclass(frozen=True)
class MemoryEntry:
    memory_id: str
    category: str
    content: str
    importance: int
    source_session_id: str | None
    tags: tuple[str, ...]
    is_confirmed: bool
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class MemoryCandidate:
    category: str
    content: str
    importance: int
    reason: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryMetadataRecord:
    key: str
    value: str
    updated_at: datetime


@dataclass(frozen=True)
class MemoryStats:
    sessions_count: int
    messages_count: int
    preferences_count: int
    long_term_memories_count: int
    schema_version: int
