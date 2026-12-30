from modules.speech.audio_input import AudioInputBackend, PipeWireAudioInput
from modules.speech.audio_output import AudioOutputBackend, PipeWireAudioOutput
from modules.speech.audio_utils import (
    AudioValidator,
    generate_pcm_wav,
    inspect_wav_audio,
)
from modules.speech.exceptions import (
    AudioDeviceError,
    AudioQualityError,
    AudioTooLongError,
    AudioTooShortError,
    MicrophoneNotFoundError,
    PlaybackInterruptedError,
    STTError,
    SilenceDetectedError,
    SpeechError,
    SpeechMemoryError,
    TTSError,
    VoiceSessionNotFoundError,
)
from modules.speech.hardware import SpeechMemoryBudget, SpeechMemoryGuard
from modules.speech.language_bridge import SpeechLanguageBridge
from modules.speech.models import (
    AudioClip,
    AudioMetrics,
    SynthesizedAudio,
    TranscriptionResult,
    VoiceSession,
    VoiceSessionState,
    VoiceTurnResult,
    WakeWordDetection,
)
from modules.speech.session_manager import CoreReply, VoiceSessionManager
from modules.speech.stt import FasterWhisperSTTEngine, STTEngine
from modules.speech.tts import (
    ESPEAK_VOICE_MAP,
    EspeakNGTTSEngine,
    HybridTTSEngine,
    PiperTTSEngine,
    TTSEngine,
)
from modules.speech.wake_word import (
    DEFAULT_WAKE_WORDS,
    TranscriptWakeWordDetector,
    WakeWordDetector,
)


__all__ = [
    "AudioClip",
    "AudioDeviceError",
    "AudioInputBackend",
    "AudioMetrics",
    "AudioOutputBackend",
    "AudioQualityError",
    "AudioTooLongError",
    "AudioTooShortError",
    "AudioValidator",
    "CoreReply",
    "DEFAULT_WAKE_WORDS",
    "ESPEAK_VOICE_MAP",
    "EspeakNGTTSEngine",
    "FasterWhisperSTTEngine",
    "HybridTTSEngine",
    "MicrophoneNotFoundError",
    "PipeWireAudioInput",
    "PipeWireAudioOutput",
    "PiperTTSEngine",
    "PlaybackInterruptedError",
    "STTError",
    "STTEngine",
    "SilenceDetectedError",
    "SpeechError",
    "SpeechLanguageBridge",
    "SpeechMemoryBudget",
    "SpeechMemoryError",
    "SpeechMemoryGuard",
    "SynthesizedAudio",
    "TTSError",
    "TTSEngine",
    "TranscriptWakeWordDetector",
    "TranscriptionResult",
    "VoiceSession",
    "VoiceSessionManager",
    "VoiceSessionNotFoundError",
    "VoiceSessionState",
    "VoiceTurnResult",
    "WakeWordDetection",
    "WakeWordDetector",
    "generate_pcm_wav",
    "inspect_wav_audio",
]
