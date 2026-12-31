from pydantic import BaseModel, Field, field_validator

from core.conversation.manager import DEFAULT_LANGUAGE


class VoiceSessionCreateRequest(BaseModel):
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    require_wake_word: bool = False
    chat_session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )


class VoiceTurnAudioRequest(BaseModel):
    audio_base64: str = Field(min_length=1)
    play_audio: bool = False


class VoiceListenRequest(BaseModel):
    duration_seconds: float = Field(default=4.0, gt=0.25, le=30.0)
    play_audio: bool = True


class SpeechSynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    speed: float = Field(default=1.0, gt=0.25, le=3.0)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty or whitespace")
        return value
