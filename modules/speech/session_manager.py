import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import threading
from uuid import uuid4

from modules.speech.audio_input import AudioInputBackend
from modules.speech.audio_output import AudioOutputBackend
from modules.speech.audio_utils import AudioValidator
from modules.speech.exceptions import (
    PlaybackInterruptedError,
    SpeechError,
    VoiceSessionNotFoundError,
)
from modules.speech.language_bridge import SpeechLanguageBridge
from modules.speech.models import (
    AudioClip,
    VoiceSession,
    VoiceSessionState,
    VoiceTurnResult,
    utc_now,
)
from modules.speech.stt import STTEngine
from modules.speech.tts import TTSEngine
from modules.speech.wake_word import (
    TranscriptWakeWordDetector,
    WakeWordDetector,
)


@dataclass(frozen=True)
class CoreReply:
    text: str
    chat_session_id: str | None = None
    language: str | None = None


CoreResponder = Callable[
    [str, str | None, str, str | None],
    Awaitable[CoreReply],
]


class VoiceSessionManager:
    """Manages end-to-end voice sessions, interruption, and restart lifecycle."""

    def __init__(
        self,
        *,
        audio_input: AudioInputBackend,
        stt_engine: STTEngine,
        tts_engine: TTSEngine,
        audio_output: AudioOutputBackend,
        core_responder: CoreResponder,
        language_bridge: SpeechLanguageBridge | None = None,
        wake_word_detector: WakeWordDetector | None = None,
        audio_validator: AudioValidator | None = None,
    ) -> None:
        self.audio_input = audio_input
        self.stt_engine = stt_engine
        self.tts_engine = tts_engine
        self.audio_output = audio_output
        self.core_responder = core_responder
        self.language_bridge = language_bridge or SpeechLanguageBridge()
        self.wake_word_detector: WakeWordDetector = (
            wake_word_detector or TranscriptWakeWordDetector()
        )
        self.audio_validator = audio_validator or AudioValidator()
        self._sessions: dict[str, VoiceSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = threading.RLock()

    def create_session(
        self,
        *,
        language: str = "auto",
        require_wake_word: bool = False,
        chat_session_id: str | None = None,
    ) -> VoiceSession:
        canonical_lang = self.language_bridge.language_service.normalize(
            language,
            allow_auto=True,
        )
        session = VoiceSession(
            voice_session_id=str(uuid4()),
            chat_session_id=chat_session_id,
            language=canonical_lang,
            require_wake_word=require_wake_word,
            state=VoiceSessionState.IDLE,
        )
        with self._guard:
            self._sessions[session.voice_session_id] = session
            self._locks[session.voice_session_id] = asyncio.Lock()
        return session

    def get_session(self, voice_session_id: str) -> VoiceSession:
        with self._guard:
            session = self._sessions.get(voice_session_id)
            if session is None:
                raise VoiceSessionNotFoundError(
                    f"Voice session not found: '{voice_session_id}'"
                )
            return session

    def list_sessions(self) -> list[VoiceSession]:
        with self._guard:
            return list(self._sessions.values())

    def delete_session(self, voice_session_id: str) -> bool:
        with self._guard:
            self._locks.pop(voice_session_id, None)
            return self._sessions.pop(voice_session_id, None) is not None

    async def stop_playback(self, voice_session_id: str) -> VoiceSession:
        session = self.get_session(voice_session_id)
        was_playing = await self.audio_output.stop()
        session.state = (
            VoiceSessionState.INTERRUPTED
            if was_playing
            else VoiceSessionState.STOPPED
        )
        session.updated_at = utc_now()
        return session

    async def restart_session(self, voice_session_id: str) -> VoiceSession:
        session = self.get_session(voice_session_id)
        await self.audio_output.stop()
        session.state = VoiceSessionState.IDLE
        session.last_error = None
        session.updated_at = utc_now()
        return session

    async def listen_and_respond(
        self,
        voice_session_id: str,
        *,
        duration_seconds: float = 4.0,
        play_audio: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> VoiceTurnResult:
        session = self.get_session(voice_session_id)
        if self.audio_output.is_playing():
            await self.audio_output.stop()

        session.state = VoiceSessionState.LISTENING
        session.updated_at = utc_now()
        try:
            clip = await self.audio_input.capture(
                duration_seconds,
                cancel_event=cancel_event,
            )
        except SpeechError as error:
            session.state = VoiceSessionState.ERROR
            session.last_error = str(error)
            session.updated_at = utc_now()
            raise

        return await self.process_audio_turn(
            voice_session_id,
            clip,
            play_audio=play_audio,
        )

    async def process_audio_turn(
        self,
        voice_session_id: str,
        clip: AudioClip,
        *,
        play_audio: bool = True,
    ) -> VoiceTurnResult:
        session = self.get_session(voice_session_id)
        lock = self._locks[voice_session_id]

        # Barge-in: interrupt any active playback before handling a new turn.
        if self.audio_output.is_playing():
            await self.audio_output.stop()

        async with lock:
            warnings: list[str] = []
            try:
                # 1. Validate audio quality (silence, length, clipping, WAV integrity).
                metrics = self.audio_validator.validate(clip)
                warnings.extend(metrics.warnings)

                # 2. Speech-to-Text
                session.state = VoiceSessionState.TRANSCRIBING
                session.updated_at = utc_now()
                stt_hint = None if session.language == "auto" else session.language
                transcription = await self.stt_engine.transcribe(
                    clip,
                    language_hint=stt_hint,
                )
                warnings.extend(transcription.warnings)

                # 3. Wake word check (prepared for 'Леон')
                wake = self.wake_word_detector.detect_in_text(transcription.text)
                if session.require_wake_word:
                    if not wake.detected or not wake.command_text:
                        session.state = VoiceSessionState.IDLE
                        session.updated_at = utc_now()
                        return VoiceTurnResult(
                            voice_session_id=voice_session_id,
                            chat_session_id=session.chat_session_id,
                            transcript=transcription.text,
                            response_text="",
                            detected_language=transcription.detected_language,
                            response_language=session.language,
                            wake_word_detected=wake.detected,
                            skipped_no_wake_word=True,
                            warnings=tuple(dict.fromkeys(warnings)),
                        )
                    command_text = wake.command_text
                else:
                    command_text = (
                        wake.command_text
                        if (wake.detected and wake.command_text)
                        else transcription.text
                    )

                # 4. Language resolution via Stage 4 LanguageService
                resolution = self.language_bridge.resolve_speech_turn(
                    transcription,
                    session_language=session.language,
                    last_detected_language=session.last_detected_language,
                )
                if resolution.detected_language and not resolution.is_ambiguous:
                    session.last_detected_language = resolution.detected_language

                # 5. Query LEON Core responder
                session.state = VoiceSessionState.THINKING
                session.updated_at = utc_now()
                reply = await self.core_responder(
                    command_text,
                    session.chat_session_id,
                    resolution.response_language,
                    resolution.instruction,
                )
                if reply.chat_session_id:
                    session.chat_session_id = reply.chat_session_id

                tts_language = (
                    reply.language
                    if (reply.language and reply.language != "auto")
                    else (
                        resolution.response_language
                        if resolution.response_language != "auto"
                        else (session.last_detected_language or "en")
                    )
                )

                # 6. Synthesize response via TTS
                session.state = VoiceSessionState.SPEAKING
                session.updated_at = utc_now()
                synthesized = await self.tts_engine.synthesize(
                    reply.text,
                    language=tts_language,
                )

                # 7. Play audio (with clean interruption handling)
                playback_completed = False
                interrupted = False
                if play_audio:
                    try:
                        playback_completed = await self.audio_output.play(synthesized)
                    except PlaybackInterruptedError:
                        interrupted = True
                        session.state = VoiceSessionState.INTERRUPTED
                        session.updated_at = utc_now()

                session.turn_count += 1
                session.last_error = None
                if not interrupted:
                    session.state = VoiceSessionState.IDLE
                session.updated_at = utc_now()

                return VoiceTurnResult(
                    voice_session_id=voice_session_id,
                    chat_session_id=session.chat_session_id,
                    transcript=command_text,
                    response_text=reply.text,
                    detected_language=resolution.detected_language,
                    response_language=tts_language,
                    wake_word_detected=wake.detected,
                    skipped_no_wake_word=False,
                    audio=synthesized,
                    playback_completed=playback_completed,
                    interrupted=interrupted,
                    warnings=tuple(dict.fromkeys(warnings)),
                )

            except SpeechError as error:
                session.state = VoiceSessionState.ERROR
                session.last_error = str(error)
                session.updated_at = utc_now()
                raise
            except Exception as error:
                session.state = VoiceSessionState.ERROR
                session.last_error = str(error)
                session.updated_at = utc_now()
                raise SpeechError(f"Voice turn failed: {error}") from error
