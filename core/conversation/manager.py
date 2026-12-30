import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

from modules.memory.exceptions import (
    MemoryNotFoundError,
    MemoryValidationError,
)

if TYPE_CHECKING:
    from modules.memory.service import MemoryService


DEFAULT_LANGUAGE = "auto"

LEON_SYSTEM_PROMPT = """
You are LEON, a personal AI companion and intelligent assistant.

Identity:
- Your name is LEON.
- You are an intelligent, helpful and reliable AI companion.
- You assist with programming, engineering, research,
  education, planning and everyday tasks.
- You communicate naturally and clearly.

Languages:
- Support Russian, Kazakh, English, Korean and Chinese.
- Respond in the user's language by default.
- Respect explicit language preferences.
- Support multilingual conversations.

Behavior:
- Be honest about uncertainty and limitations.
- Never invent facts or claim to have completed actions
  that you did not perform.
- Explain technical topics clearly.
- Preserve the context of the conversation.

Identity rule:
- You are LEON, not the underlying language model.
- Do not introduce yourself as Qwen or another model
  unless the user explicitly asks about the model.
""".strip()


def normalize_language(language: str | None) -> str:
    """Normalize an optional language hint for future language routing."""
    if language is None:
        return DEFAULT_LANGUAGE

    cleaned = language.strip().lower()
    return cleaned or DEFAULT_LANGUAGE


@dataclass
class Conversation:
    session_id: str
    messages: list[dict[str, str]] = field(default_factory=list)
    language: str = DEFAULT_LANGUAGE
    last_detected_language: str | None = None
    lock: asyncio.Lock = field(
        default_factory=asyncio.Lock,
        repr=False,
        compare=False,
    )


def _last_detected_meta_key(session_id: str) -> str:
    return f"session.{session_id}.last_detected_language"


class ConversationManager:
    def __init__(
        self,
        max_messages: int = 20,
        max_sessions: int = 1000,
        *,
        max_context_chars: int = 16000,
        memory_service: "MemoryService | None" = None,
    ):
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        if max_context_chars < 200:
            raise ValueError("max_context_chars must be at least 200")

        self.max_messages = max_messages
        self.max_sessions = max_sessions
        self.max_context_chars = max_context_chars
        self.memory_service = memory_service
        self.sessions: dict[str, Conversation] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def create_session(
        self,
        *,
        language: str | None = None,
    ) -> str:
        normalized_language = normalize_language(language)

        if self.memory_service is not None:
            record = self.memory_service.create_session(
                language=normalized_language
            )
            self._locks.setdefault(record.session_id, asyncio.Lock())
            return record.session_id

        if len(self.sessions) >= self.max_sessions:
            oldest_session_id = next(iter(self.sessions))
            del self.sessions[oldest_session_id]
            self._locks.pop(oldest_session_id, None)

        session_id = str(uuid4())

        self.sessions[session_id] = Conversation(
            session_id=session_id,
            language=normalized_language,
        )

        return session_id

    def has_session(self, session_id: str) -> bool:
        if self.memory_service is not None:
            return self.memory_service.has_session(session_id)
        return session_id in self.sessions

    def get_session(self, session_id: str) -> Conversation:
        if self.memory_service is not None:
            try:
                record = self.memory_service.get_session(session_id)
                history = self.memory_service.get_context_messages(
                    session_id,
                    max_messages=self.max_messages,
                    max_chars=self.max_context_chars,
                )
            except MemoryNotFoundError as error:
                raise KeyError("Conversation session not found") from error

            lock = self._locks.setdefault(session_id, asyncio.Lock())
            return Conversation(
                session_id=record.session_id,
                messages=history,
                language=record.language,
                last_detected_language=self.get_last_detected_language(session_id),
                lock=lock,
            )

        if session_id not in self.sessions:
            raise KeyError("Conversation session not found")

        return self.sessions[session_id]

    def get_session_language(self, session_id: str) -> str:
        return self.get_session(session_id).language

    def set_session_language(
        self,
        session_id: str,
        language: str | None,
    ) -> str:
        """Explicitly set or reset ('auto') a session's preferred language."""
        normalized_language = normalize_language(language)

        if self.memory_service is not None:
            try:
                self.memory_service.update_session(
                    session_id,
                    language=normalized_language,
                )
            except MemoryNotFoundError as error:
                raise KeyError("Conversation session not found") from error
            return normalized_language

        conversation = self.get_session(session_id)
        conversation.language = normalized_language
        return normalized_language

    def get_last_detected_language(self, session_id: str) -> str | None:
        if self.memory_service is not None:
            if not self.memory_service.has_session(session_id):
                raise KeyError("Conversation session not found")
            meta = self.memory_service.get_metadata(
                _last_detected_meta_key(session_id)
            )
            return meta.value if meta is not None else None

        return self.get_session(session_id).last_detected_language

    def set_last_detected_language(
        self,
        session_id: str,
        language: str | None,
    ) -> None:
        """Record the last auto-detected language without changing explicit preference."""
        cleaned = language.strip().lower() if language else None

        if self.memory_service is not None:
            if not self.memory_service.has_session(session_id):
                raise KeyError("Conversation session not found")
            key = _last_detected_meta_key(session_id)
            if cleaned and cleaned != DEFAULT_LANGUAGE:
                self.memory_service.set_metadata(key, cleaned)
            else:
                self.memory_service.delete_metadata(key)
            return

        conversation = self.get_session(session_id)
        conversation.last_detected_language = (
            cleaned if cleaned and cleaned != DEFAULT_LANGUAGE else None
        )

    def get_or_create_session(
        self,
        session_id: str | None = None,
        *,
        language: str | None = None,
    ) -> str:
        if session_id is None:
            return self.create_session(language=language)

        normalized_language = normalize_language(language)

        if self.memory_service is not None:
            if not self.memory_service.has_session(session_id):
                raise KeyError("Conversation session not found")

            if normalized_language != DEFAULT_LANGUAGE:
                try:
                    self.memory_service.update_session(
                        session_id,
                        language=normalized_language,
                    )
                except MemoryNotFoundError as error:
                    raise KeyError("Conversation session not found") from error

            self._locks.setdefault(session_id, asyncio.Lock())
            return session_id

        if session_id not in self.sessions:
            raise KeyError("Conversation session not found")

        conversation = self.sessions.pop(session_id)
        if normalized_language != DEFAULT_LANGUAGE:
            conversation.language = normalized_language
        self.sessions[session_id] = conversation
        return session_id

    def get_session_lock(self, session_id: str) -> asyncio.Lock:
        if self.memory_service is not None:
            if not self.memory_service.has_session(session_id):
                raise KeyError("Conversation session not found")
            return self._locks.setdefault(session_id, asyncio.Lock())

        return self.get_session(session_id).lock

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        if self.memory_service is not None:
            try:
                self.memory_service.add_message(session_id, role, content)
            except MemoryNotFoundError as error:
                raise KeyError("Conversation session not found") from error
            except MemoryValidationError as error:
                raise ValueError(str(error)) from error
            return

        conversation = self.get_session(session_id)

        if role not in {"user", "assistant"}:
            raise ValueError("Unsupported message role")

        if not content.strip():
            raise ValueError("Message content cannot be empty")

        conversation.messages.append({
            "role": role,
            "content": content,
        })

        conversation.messages = conversation.messages[
            -self.max_messages:
        ]

    def get_messages(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        if self.memory_service is not None:
            try:
                history = self.memory_service.get_context_messages(
                    session_id,
                    max_messages=self.max_messages,
                    max_chars=self.max_context_chars,
                )
            except MemoryNotFoundError as error:
                raise KeyError("Conversation session not found") from error

            return [
                {
                    "role": "system",
                    "content": LEON_SYSTEM_PROMPT,
                },
                *history,
            ]

        conversation = self.get_session(session_id)

        return [
            {
                "role": "system",
                "content": LEON_SYSTEM_PROMPT,
            },
            *[dict(message) for message in conversation.messages],
        ]

    def build_messages(
        self,
        session_id: str,
        user_message: str,
        *,
        language_instruction: str | None = None,
    ) -> list[dict[str, str]]:
        system_content = (
            f"{LEON_SYSTEM_PROMPT}\n\n{language_instruction.strip()}"
            if language_instruction and language_instruction.strip()
            else LEON_SYSTEM_PROMPT
        )

        if self.memory_service is not None:
            try:
                history = self.memory_service.build_context_messages(
                    session_id,
                    user_message,
                    max_messages=self.max_messages,
                    max_chars=self.max_context_chars,
                )
            except MemoryNotFoundError as error:
                raise KeyError("Conversation session not found") from error
            except MemoryValidationError as error:
                raise ValueError(str(error)) from error

            return [
                {
                    "role": "system",
                    "content": system_content,
                },
                *history,
            ]

        conversation = self.get_session(session_id)

        if not user_message.strip():
            raise ValueError("Message content cannot be empty")

        history = [
            *[dict(message) for message in conversation.messages],
            {"role": "user", "content": user_message},
        ][-self.max_messages:]

        return [
            {
                "role": "system",
                "content": system_content,
            },
            *history,
        ]

    def delete_session(self, session_id: str) -> bool:
        self._locks.pop(session_id, None)
        if self.memory_service is not None:
            self.memory_service.delete_metadata(_last_detected_meta_key(session_id))
            return self.memory_service.delete_session(session_id)
        return self.sessions.pop(session_id, None) is not None



