from pydantic import BaseModel, Field, field_validator

from core.conversation.manager import DEFAULT_LANGUAGE


class VisionAnalyzeRequest(BaseModel):
    file_path: str | None = Field(default=None, min_length=1, max_length=4096)
    image_base64: str | None = Field(default=None, min_length=1)
    filename: str | None = Field(default=None, min_length=1, max_length=256)
    prompt: str | None = Field(default=None, max_length=2000)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    model: str | None = Field(default=None, min_length=1, max_length=128)


class VisionChatRequest(VisionAnalyzeRequest):
    message: str = Field(min_length=1, max_length=20000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    chat_model: str | None = Field(default=None, min_length=1, max_length=128)
    chat_provider: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("message")
    @classmethod
    def validate_vision_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace")
        return value


class IntegrationExecuteRequest(BaseModel):
    operation: str = Field(min_length=1, max_length=128)
    payload: dict[str, object] = Field(default_factory=dict)
    is_write: bool = False
    approved: bool = False

    @field_validator("operation")
    @classmethod
    def validate_operation(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("operation cannot be empty")
        return cleaned


class BackupCreateRequest(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=32)
