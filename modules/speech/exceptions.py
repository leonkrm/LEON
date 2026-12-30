class SpeechError(RuntimeError):
    """Base exception for LEON Speech System."""


class MicrophoneNotFoundError(SpeechError):
    """Raised when no microphone input device is detected."""


class AudioDeviceError(SpeechError):
    """Raised when an audio input or output device/backend is unavailable."""


class AudioQualityError(SpeechError):
    """Raised when audio input is malformed, corrupted, or unusable quality."""


class SilenceDetectedError(AudioQualityError):
    """Raised when captured audio contains only silence."""


class AudioTooShortError(AudioQualityError):
    """Raised when captured audio is shorter than the minimum allowed duration."""


class AudioTooLongError(AudioQualityError):
    """Raised when captured audio exceeds the maximum allowed duration."""


class STTError(SpeechError):
    """Raised when Speech-to-Text transcription fails."""


class TTSError(SpeechError):
    """Raised when Text-to-Speech synthesis fails."""


class PlaybackInterruptedError(SpeechError):
    """Raised when audio playback is interrupted before completion."""


class SpeechMemoryError(SpeechError):
    """Raised when available RAM or GPU VRAM is insufficient for a speech model."""


class VoiceSessionNotFoundError(SpeechError):
    """Raised when a requested voice session does not exist."""
