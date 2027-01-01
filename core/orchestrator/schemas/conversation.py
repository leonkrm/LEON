from pydantic import BaseModel, Field, field_validator

from core.conversation.manager import DEFAULT_LANGUAGE


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Existing conversation session ID. Omit or pass null to create "
            "a new session; unknown IDs return HTTP 404."
        ),
    )
    language: str = Field(
        default=DEFAULT_LANGUAGE,
        min_length=1,
        max_length=32,
        description=(
            "Response language ('auto', 'ru', 'kk', 'en', 'ko', 'zh' or "
            "supported aliases). Explicit non-'auto' values pin the session "
            "language; 'auto' respects existing session/user preferences "
            "or auto-detects the message language."
        ),
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Optional model override (e.g. 'qwen3:8b' or 'provider/model'). "
            "Uses active router default when omitted."
        ),
    )
    provider: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "Optional provider override. Uses active router default when omitted."
        ),
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace")
        return value

    @field_validator("session_id", "model", "provider")
    @classmethod
    def validate_optional_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier cannot be empty or whitespace")
        return cleaned

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class ChatResponse(BaseModel):
    session_id: str
    assistant: str
    message: str
    model: str
    provider: str
    status: str
    language: str = DEFAULT_LANGUAGE
    detected_language: str | None = None
    language_source: str = "detected"


class SessionCreateRequest(BaseModel):
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class SessionCreateResponse(BaseModel):
    session_id: str
    language: str = DEFAULT_LANGUAGE
    status: str


class SessionDeleteResponse(BaseModel):
    session_id: str
    status: str


class LanguagePreferenceRequest(BaseModel):
    language: str = Field(min_length=1, max_length=32)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class SessionLanguageResponse(BaseModel):
    session_id: str
    language: str
    last_detected_language: str | None = None
    locked: bool


class UserLanguagePreferenceResponse(BaseModel):
    language: str
    locked: bool


class ActiveModelRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    provider: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model cannot be empty")
        return cleaned


class ModelUnloadRequest(BaseModel):
    model: str | None = Field(default=None, min_length=1, max_length=128)
    provider: str | None = Field(default=None, min_length=1, max_length=64)
