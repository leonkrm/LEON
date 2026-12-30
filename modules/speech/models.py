from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VoiceSessionState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass(frozen=True)
class AudioMetrics:
    duration_seconds: float
    sample_rate: int
    channels: int
    sample_width: int
    rms_level: float
    peak_level: float
    clipping_ratio: float
    is_silence: bool
    is_too_short: bool
    is_too_long: bool
    is_poor_quality: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AudioClip:
    wav_bytes: bytes
    sample_rate: int = 16000
    channels: int = 1
    duration_seconds: float | None = None
    source: str = "microphone"


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    detected_language: str | None
    confidence: float
    engine: str
    duration_seconds: float | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SynthesizedAudio:
    wav_bytes: bytes
    language: str
    engine: str
    voice: str
    sample_rate: int
    duration_seconds: float


@dataclass(frozen=True)
class WakeWordDetection:
    detected: bool
    wake_word: str | None
    command_text: str
    confidence: float = 0.0


@dataclass(frozen=True)
class VoiceTurnResult:
    voice_session_id: str
    chat_session_id: str | None
    transcript: str
    response_text: str
    detected_language: str | None
    response_language: str
    wake_word_detected: bool
    skipped_no_wake_word: bool = False
    audio: SynthesizedAudio | None = None
    playback_completed: bool = False
    interrupted: bool = False
    warnings: tuple[str, ...] = ()


@dataclass
class VoiceSession:
    voice_session_id: str
    chat_session_id: str | None = None
    language: str = "auto"
    last_detected_language: str | None = None
    require_wake_word: bool = False
    state: VoiceSessionState = VoiceSessionState.IDLE
    turn_count: int = 0
    last_error: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
