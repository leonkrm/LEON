from collections.abc import Iterable
from uuid import uuid4

from modules.memory.exceptions import (
    MemoryConsentError,
    MemoryNotFoundError,
    MemoryValidationError,
)
from modules.memory.models import (
    CONSENT_ALLOW_AUTO_EXTRACT_KEY,
    CONSENT_ALLOW_LONG_TERM_KEY,
    CONSENT_REQUIRE_CONFIRMATION_KEY,
    MemoryCandidate,
    MemoryConsentSettings,
    MemoryEntry,
    MemoryMetadataRecord,
    MemoryStats,
    MessageRecord,
    SessionRecord,
    UserPreference,
    VALID_MEMORY_CATEGORIES,
    VALID_MESSAGE_ROLES,
    VALID_PREFERENCE_TYPES,
    estimate_tokens,
    utc_now,
)
from modules.memory.repository import MemoryRepository
from modules.memory.security import (
    assert_no_secrets,
    assert_safe_key_value,
    redact_secrets,
)
from modules.memory.selector import MemorySelector


def _parse_bool(value: str, *, default: bool) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    if tags is None:
        return ()

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        cleaned = raw.strip().lower()
        if not cleaned or cleaned in seen:
            continue
        assert_no_secrets(cleaned, field_name="memory tag")
        seen.add(cleaned)
        normalized.append(cleaned)

    return tuple(normalized)


class MemoryService:
    """Framework-agnostic business logic for LEON Persistent Memory.

    Separates Conversation History, User Preferences, Long-term Memory,
    and Memory Metadata behind a storage-agnostic MemoryRepository.
    """

    def __init__(
        self,
        repository: MemoryRepository,
        *,
        max_context_messages: int = 20,
        max_context_chars: int = 16000,
        selector: MemorySelector | None = None,
    ) -> None:
        if max_context_messages < 2:
            raise MemoryValidationError(
                "max_context_messages must be at least 2"
            )
        if max_context_chars < 200:
            raise MemoryValidationError(
                "max_context_chars must be at least 200"
            )

        self.repository = repository
        self.max_context_messages = max_context_messages
        self.max_context_chars = max_context_chars
        self.selector = selector or MemorySelector()

    def initialize(self) -> None:
        self.repository.initialize()

    def health_check(self) -> bool:
        return self.repository.health_check()

    def close(self) -> None:
        self.repository.close()

    # ------------------------------------------------------------------
    # 1. Conversation History
    # ------------------------------------------------------------------

    def create_session(
        self,
        *,
        session_id: str | None = None,
        language: str = "auto",
        title: str | None = None,
    ) -> SessionRecord:
        resolved_id = session_id.strip() if session_id is not None else str(uuid4())
        if not resolved_id:
            raise MemoryValidationError("session_id cannot be empty")

        cleaned_language = language.strip().lower() or "auto"
        cleaned_title = title.strip() if title is not None else None
        if cleaned_title:
            assert_no_secrets(cleaned_title, field_name="session title")

        return self.repository.create_session(
            resolved_id,
            language=cleaned_language,
            title=cleaned_title,
        )

    def has_session(self, session_id: str) -> bool:
        return self.repository.get_session(session_id) is not None

    def get_session(self, session_id: str) -> SessionRecord:
        session = self.repository.get_session(session_id)
        if session is None:
            raise MemoryNotFoundError("Conversation session not found")
        return session

    def list_sessions(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SessionRecord]:
        if limit < 1 or offset < 0:
            raise MemoryValidationError("Invalid pagination parameters")
        return self.repository.list_sessions(limit=limit, offset=offset)

    def update_session(
        self,
        session_id: str,
        *,
        language: str | None = None,
        title: str | None = None,
    ) -> SessionRecord:
        cleaned_language = (
            language.strip().lower() if language is not None else None
        )
        cleaned_title = title.strip() if title is not None else None
        if cleaned_title:
            assert_no_secrets(cleaned_title, field_name="session title")

        return self.repository.update_session(
            session_id,
            language=cleaned_language,
            title=cleaned_title,
        )

    def delete_session(self, session_id: str) -> bool:
        return self.repository.delete_session(session_id)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> MessageRecord:
        if role not in VALID_MESSAGE_ROLES:
            raise MemoryValidationError("Unsupported message role")
        if not content.strip():
            raise MemoryValidationError("Message content cannot be empty")

        # Never persist plaintext secrets into conversation history.
        sanitized_content = redact_secrets(content)
        tokens = estimate_tokens(sanitized_content)

        return self.repository.add_message(
            session_id,
            role,
            sanitized_content,
            token_estimate=tokens,
        )

    def get_history(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[MessageRecord]:
        if limit is not None and limit < 1:
            raise MemoryValidationError("limit must be positive")
        return self.repository.get_messages(session_id, limit=limit)

    def get_context_messages(
        self,
        session_id: str,
        *,
        max_messages: int | None = None,
        max_chars: int | None = None,
    ) -> list[dict[str, str]]:
        """Load session history trimmed by both message count and character budget."""
        msg_limit = max_messages if max_messages is not None else self.max_context_messages
        char_limit = max_chars if max_chars is not None else self.max_context_chars

        if msg_limit < 1:
            raise MemoryValidationError("max_messages must be positive")
        if char_limit < 1:
            raise MemoryValidationError("max_chars must be positive")

        records = self.repository.get_messages(session_id, limit=msg_limit)
        return self._trim_by_char_budget(
            [{"role": item.role, "content": item.content} for item in records],
            char_limit=char_limit,
        )

    def build_context_messages(
        self,
        session_id: str,
        user_message: str,
        *,
        max_messages: int | None = None,
        max_chars: int | None = None,
    ) -> list[dict[str, str]]:
        """Build bounded message window including a pending user turn without persisting it."""
        if not user_message.strip():
            raise MemoryValidationError("Message content cannot be empty")

        msg_limit = max_messages if max_messages is not None else self.max_context_messages
        char_limit = max_chars if max_chars is not None else self.max_context_chars

        if msg_limit < 1:
            raise MemoryValidationError("max_messages must be positive")
        if char_limit < 1:
            raise MemoryValidationError("max_chars must be positive")

        prior_limit = max(0, msg_limit - 1)
        prior_records = (
            self.repository.get_messages(session_id, limit=prior_limit)
            if prior_limit > 0
            else []
        )
        # Validate session exists even if prior_limit == 0.
        if prior_limit == 0:
            self.get_session(session_id)

        combined = [
            *[{"role": item.role, "content": item.content} for item in prior_records],
            {"role": "user", "content": user_message},
        ]
        return self._trim_by_char_budget(combined, char_limit=char_limit)

    @staticmethod
    def _trim_by_char_budget(
        messages: list[dict[str, str]],
        *,
        char_limit: int,
    ) -> list[dict[str, str]]:
        if not messages:
            return []

        selected_reversed: list[dict[str, str]] = []
        used_chars = 0

        for index, message in enumerate(reversed(messages)):
            content_len = len(message["content"])
            if index == 0:
                # Always preserve the newest message even if it alone exceeds char_limit.
                selected_reversed.append(dict(message))
                used_chars += content_len
                continue

            if used_chars + content_len > char_limit:
                break

            selected_reversed.append(dict(message))
            used_chars += content_len

        selected_reversed.reverse()
        return selected_reversed

    # ------------------------------------------------------------------
    # 2. User Preferences & Consent Controls
    # ------------------------------------------------------------------

    def set_preference(
        self,
        key: str,
        value: str,
        *,
        value_type: str = "str",
    ) -> UserPreference:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Preference key cannot be empty")
        if value_type not in VALID_PREFERENCE_TYPES:
            raise MemoryValidationError(
                f"Unsupported preference value_type: {value_type}"
            )

        assert_safe_key_value(cleaned_key, value)
        return self.repository.set_preference(
            cleaned_key,
            value,
            value_type=value_type,
        )

    def get_preference(self, key: str) -> UserPreference | None:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Preference key cannot be empty")
        return self.repository.get_preference(cleaned_key)

    def list_preferences(self) -> list[UserPreference]:
        return self.repository.list_preferences()

    def delete_preference(self, key: str) -> bool:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Preference key cannot be empty")
        return self.repository.delete_preference(cleaned_key)

    def get_consent_settings(self) -> MemoryConsentSettings:
        allow_lt = self.repository.get_preference(CONSENT_ALLOW_LONG_TERM_KEY)
        allow_auto = self.repository.get_preference(CONSENT_ALLOW_AUTO_EXTRACT_KEY)
        require_confirm = self.repository.get_preference(
            CONSENT_REQUIRE_CONFIRMATION_KEY
        )

        timestamps = [
            pref.updated_at
            for pref in (allow_lt, allow_auto, require_confirm)
            if pref is not None
        ]

        return MemoryConsentSettings(
            allow_long_term_memory=(
                _parse_bool(allow_lt.value, default=True)
                if allow_lt is not None
                else True
            ),
            allow_auto_extraction=(
                _parse_bool(allow_auto.value, default=False)
                if allow_auto is not None
                else False
            ),
            require_explicit_confirmation=(
                _parse_bool(require_confirm.value, default=True)
                if require_confirm is not None
                else True
            ),
            updated_at=max(timestamps) if timestamps else None,
        )

    def update_consent_settings(
        self,
        *,
        allow_long_term_memory: bool | None = None,
        allow_auto_extraction: bool | None = None,
        require_explicit_confirmation: bool | None = None,
    ) -> MemoryConsentSettings:
        if allow_long_term_memory is not None:
            self.repository.set_preference(
                CONSENT_ALLOW_LONG_TERM_KEY,
                "true" if allow_long_term_memory else "false",
                value_type="bool",
            )
        if allow_auto_extraction is not None:
            self.repository.set_preference(
                CONSENT_ALLOW_AUTO_EXTRACT_KEY,
                "true" if allow_auto_extraction else "false",
                value_type="bool",
            )
        if require_explicit_confirmation is not None:
            self.repository.set_preference(
                CONSENT_REQUIRE_CONFIRMATION_KEY,
                "true" if require_explicit_confirmation else "false",
                value_type="bool",
            )

        return self.get_consent_settings()

    # ------------------------------------------------------------------
    # 3. Long-term Memory (User-Controlled)
    # ------------------------------------------------------------------

    def add_memory(
        self,
        content: str,
        *,
        category: str = "note",
        importance: int = 3,
        source_session_id: str | None = None,
        tags: Iterable[str] | None = None,
        is_confirmed: bool = True,
    ) -> MemoryEntry:
        consent = self.get_consent_settings()
        if not consent.allow_long_term_memory:
            raise MemoryConsentError(
                "Long-term memory storage is disabled by user consent settings"
            )

        cleaned_content = content.strip()
        if not cleaned_content:
            raise MemoryValidationError("Memory content cannot be empty")
        assert_no_secrets(cleaned_content, field_name="memory content")

        cleaned_category = category.strip().lower()
        if cleaned_category not in VALID_MEMORY_CATEGORIES:
            raise MemoryValidationError(
                f"Unsupported memory category: {category}"
            )
        if not (1 <= importance <= 5):
            raise MemoryValidationError("importance must be between 1 and 5")

        if source_session_id is not None and not self.has_session(source_session_id):
            raise MemoryNotFoundError("Source conversation session not found")

        now = utc_now()
        entry = MemoryEntry(
            memory_id=str(uuid4()),
            category=cleaned_category,
            content=cleaned_content,
            importance=importance,
            source_session_id=source_session_id,
            tags=_normalize_tags(tags),
            is_confirmed=is_confirmed,
            created_at=now,
            updated_at=now,
        )
        return self.repository.add_memory(entry)

    def get_memory(self, memory_id: str) -> MemoryEntry:
        entry = self.repository.get_memory(memory_id)
        if entry is None:
            raise MemoryNotFoundError("Memory entry not found")
        return entry

    def list_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryEntry]:
        if limit < 1 or offset < 0:
            raise MemoryValidationError("Invalid pagination parameters")

        cleaned_category = category.strip().lower() if category is not None else None
        if cleaned_category is not None and cleaned_category not in VALID_MEMORY_CATEGORIES:
            raise MemoryValidationError(
                f"Unsupported memory category: {category}"
            )

        return self.repository.list_memories(
            category=cleaned_category,
            limit=limit,
            offset=offset,
        )

    def search_memories(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise MemoryValidationError("Search query cannot be empty")
        if limit < 1:
            raise MemoryValidationError("limit must be positive")

        cleaned_category = category.strip().lower() if category is not None else None
        if cleaned_category is not None and cleaned_category not in VALID_MEMORY_CATEGORIES:
            raise MemoryValidationError(
                f"Unsupported memory category: {category}"
            )

        return self.repository.search_memories(
            cleaned_query,
            category=cleaned_category,
            limit=limit,
        )

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        tags: Iterable[str] | None = None,
        is_confirmed: bool | None = None,
    ) -> MemoryEntry:
        cleaned_content: str | None = None
        if content is not None:
            cleaned_content = content.strip()
            if not cleaned_content:
                raise MemoryValidationError("Memory content cannot be empty")
            assert_no_secrets(cleaned_content, field_name="memory content")

        cleaned_category: str | None = None
        if category is not None:
            cleaned_category = category.strip().lower()
            if cleaned_category not in VALID_MEMORY_CATEGORIES:
                raise MemoryValidationError(
                    f"Unsupported memory category: {category}"
                )

        if importance is not None and not (1 <= importance <= 5):
            raise MemoryValidationError("importance must be between 1 and 5")

        normalized_tags = _normalize_tags(tags) if tags is not None else None

        return self.repository.update_memory(
            memory_id,
            content=cleaned_content,
            category=cleaned_category,
            importance=importance,
            tags=normalized_tags,
            is_confirmed=is_confirmed,
        )

    def delete_memory(self, memory_id: str) -> bool:
        return self.repository.delete_memory(memory_id)

    def select_memory_candidates(self, text: str) -> list[MemoryCandidate]:
        """Extract candidate memories without writing them to storage."""
        return self.selector.select_candidates(text)

    def evaluate_message_for_long_term_memory(
        self,
        text: str,
        *,
        source_session_id: str | None = None,
    ) -> tuple[list[MemoryCandidate], list[MemoryEntry]]:
        """Evaluate a message for useful long-term memory under user consent rules.

        By default, returns proposed candidates without saving anything.
        Auto-saving occurs ONLY when the user explicitly enables
        allow_long_term_memory=True, allow_auto_extraction=True, and
        require_explicit_confirmation=False.
        """
        consent = self.get_consent_settings()
        if not consent.allow_long_term_memory:
            return [], []

        candidates = self.selector.select_candidates(text)
        if not candidates:
            return [], []

        should_auto_save = (
            consent.allow_auto_extraction
            and not consent.require_explicit_confirmation
        )
        if not should_auto_save:
            return candidates, []

        saved: list[MemoryEntry] = []
        for candidate in candidates:
            saved.append(
                self.add_memory(
                    candidate.content,
                    category=candidate.category,
                    importance=candidate.importance,
                    source_session_id=source_session_id,
                    tags=candidate.tags,
                    is_confirmed=True,
                )
            )

        return candidates, saved

    # ------------------------------------------------------------------
    # 4. Memory Metadata & Stats
    # ------------------------------------------------------------------

    def set_metadata(self, key: str, value: str) -> MemoryMetadataRecord:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Metadata key cannot be empty")
        assert_safe_key_value(cleaned_key, value)
        return self.repository.set_metadata(cleaned_key, value)

    def get_metadata(self, key: str) -> MemoryMetadataRecord | None:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Metadata key cannot be empty")
        return self.repository.get_metadata(cleaned_key)

    def list_metadata(self) -> list[MemoryMetadataRecord]:
        return self.repository.list_metadata()

    def delete_metadata(self, key: str) -> bool:
        cleaned_key = key.strip()
        if not cleaned_key:
            raise MemoryValidationError("Metadata key cannot be empty")
        return self.repository.delete_metadata(cleaned_key)

    def get_stats(self) -> MemoryStats:
        return self.repository.get_stats()
