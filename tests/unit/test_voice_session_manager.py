import asyncio

import pytest

from core.language import LanguageService, load_language_registry
from modules.speech import (
    AudioClip,
    AudioDeviceError,
    CoreReply,
    MicrophoneNotFoundError,
    PlaybackInterruptedError,
    STTError,
    SpeechLanguageBridge,
    SynthesizedAudio,
    TTSError,
    TranscriptionResult,
    VoiceSessionManager,
    VoiceSessionState,
    generate_pcm_wav,
)


class FakeAudioInput:
    def __init__(
        self,
        *,
        clip: AudioClip | None = None,
        fail_with: Exception | None = None,
        has_mic: bool = True,
    ) -> None:
        self.clip = clip or AudioClip(
            wav_bytes=generate_pcm_wav(duration_seconds=1.0, amplitude=0.25)
        )
        self.fail_with = fail_with
        self._has_mic = has_mic

    @property
    def backend_name(self) -> str:
        return "fake_mic"

    def is_available(self) -> bool:
        return True

    def has_microphone(self) -> bool:
        return self._has_mic

    async def capture(
        self,
        duration_seconds: float,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        cancel_event: asyncio.Event | None = None,
    ) -> AudioClip:
        if not self._has_mic:
            raise MicrophoneNotFoundError("No microphone detected")
        if self.fail_with is not None:
            raise self.fail_with
        return self.clip


class FakeSTTEngine:
    def __init__(
        self,
        *,
        transcript: str = "Привет, Леон!",
        detected_language: str | None = "ru",
        fail_with: Exception | None = None,
    ) -> None:
        self.transcript = transcript
        self.detected_language = detected_language
        self.fail_with = fail_with

    @property
    def engine_name(self) -> str:
        return "fake_stt"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("ru", "kk", "en", "ko", "zh")

    def is_available(self) -> bool:
        return True

    async def transcribe(
        self,
        audio: AudioClip,
        *,
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        if self.fail_with is not None:
            raise self.fail_with
        return TranscriptionResult(
            text=self.transcript,
            detected_language=self.detected_language,
            confidence=0.95,
            engine="fake_stt",
            duration_seconds=1.0,
        )


class FakeTTSEngine:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.calls: list[tuple[str, str]] = []

    @property
    def engine_name(self) -> str:
        return "fake_tts"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("ru", "kk", "en", "ko", "zh")

    def is_available(self) -> bool:
        return True

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        speed: float = 1.0,
    ) -> SynthesizedAudio:
        self.calls.append((text, language))
        if self.fail_with is not None:
            raise self.fail_with
        wav = generate_pcm_wav(duration_seconds=0.6, amplitude=0.2)
        return SynthesizedAudio(
            wav_bytes=wav,
            language=language,
            engine="fake_tts",
            voice=language,
            sample_rate=16000,
            duration_seconds=0.6,
        )


class FakeAudioOutput:
    def __init__(
        self,
        *,
        play_delay: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        self.play_delay = play_delay
        self.fail_with = fail_with
        self._playing = False
        self._stop_event = asyncio.Event()
        self.started_event = asyncio.Event()
        self.played_count = 0

    @property
    def backend_name(self) -> str:
        return "fake_speaker"

    def is_available(self) -> bool:
        return True

    def is_playing(self) -> bool:
        return self._playing

    async def stop(self) -> bool:
        if not self._playing:
            return False
        self._stop_event.set()
        return True

    async def play(self, audio: SynthesizedAudio) -> bool:
        if self.fail_with is not None:
            raise self.fail_with

        self._playing = True
        self._stop_event.clear()
        self.started_event.set()
        try:
            if self.play_delay > 0:
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self.play_delay,
                    )
                    raise PlaybackInterruptedError("Playback stopped")
                except asyncio.TimeoutError:
                    pass
            self.played_count += 1
            return True
        finally:
            self._playing = False


def _make_manager(
    *,
    audio_input: FakeAudioInput | None = None,
    stt: FakeSTTEngine | None = None,
    tts: FakeTTSEngine | None = None,
    output: FakeAudioOutput | None = None,
) -> tuple[VoiceSessionManager, list[tuple[str, str]]]:
    core_calls: list[tuple[str, str]] = []

    async def responder(
        text: str,
        chat_session_id: str | None,
        response_language: str,
        language_instruction: str | None,
    ) -> CoreReply:
        core_calls.append((text, response_language))
        return CoreReply(
            text=f"LEON({response_language}): {text}",
            chat_session_id=chat_session_id or "chat-1",
            language=response_language,
        )

    manager = VoiceSessionManager(
        audio_input=audio_input or FakeAudioInput(),
        stt_engine=stt or FakeSTTEngine(),
        tts_engine=tts or FakeTTSEngine(),
        audio_output=output or FakeAudioOutput(),
        core_responder=responder,
        language_bridge=SpeechLanguageBridge(
            LanguageService(registry=load_language_registry())
        ),
    )
    return manager, core_calls


@pytest.mark.asyncio
async def test_voice_session_multilingual_turns_and_wake_word() -> None:
    stt = FakeSTTEngine()
    tts = FakeTTSEngine()
    output = FakeAudioOutput()
    manager, core_calls = _make_manager(stt=stt, tts=tts, output=output)

    session = manager.create_session(language="auto", require_wake_word=True)
    clip = AudioClip(wav_bytes=generate_pcm_wav(duration_seconds=1.0, amplitude=0.25))

    # Utterance WITHOUT wake word 'Леон' is skipped cleanly.
    stt.transcript = "Просто разговор в комнате"
    stt.detected_language = "ru"
    skipped = await manager.process_audio_turn(session.voice_session_id, clip)
    assert skipped.skipped_no_wake_word is True
    assert skipped.wake_word_detected is False
    assert core_calls == []

    # Utterances WITH wake word across all 5 languages work and synthesize in target language.
    for phrase, stt_lang, expected_lang, expected_cmd in (
        ("Леон, расскажи про архитектуру.", "ru", "ru", "расскажи про архитектуру."),
        ("Сәлем, Леон, бүгін ауа райы қандай?", "kk", "kk", "бүгін ауа райы қандай?"),
        ("Hey Leon, check my schedule.", "en", "en", "check my schedule."),
        ("레온, 오늘 할 일 정리해 줘.", "ko", "ko", "오늘 할 일 정리해 줘."),
        ("里昂，请帮我总结一下今天的计划。", "zh", "zh", "请帮我总结一下今天的计划。"),
    ):
        stt.transcript = phrase
        stt.detected_language = stt_lang
        turn = await manager.process_audio_turn(session.voice_session_id, clip)
        assert turn.skipped_no_wake_word is False
        assert turn.wake_word_detected is True
        assert turn.transcript == expected_cmd
        assert turn.response_language == expected_lang
        assert turn.playback_completed is True

    assert output.played_count == 5
    assert [lang for _, lang in tts.calls] == ["ru", "kk", "en", "ko", "zh"]


@pytest.mark.asyncio
async def test_playback_interruption_and_session_restart() -> None:
    output = FakeAudioOutput(play_delay=3.0)
    manager, _ = _make_manager(output=output)
    session = manager.create_session(language="ru")
    clip = AudioClip(wav_bytes=generate_pcm_wav(duration_seconds=1.0, amplitude=0.25))

    turn_task = asyncio.create_task(
        manager.process_audio_turn(session.voice_session_id, clip)
    )
    await output.started_event.wait()

    # User stops playback mid-utterance.
    stopped = await manager.stop_playback(session.voice_session_id)
    assert stopped.state == VoiceSessionState.INTERRUPTED

    turn_result = await turn_task
    assert turn_result.interrupted is True
    assert turn_result.playback_completed is False

    # Restart session and verify a new turn completes cleanly.
    output.play_delay = 0.0
    restarted = await manager.restart_session(session.voice_session_id)
    assert restarted.state == VoiceSessionState.IDLE
    assert restarted.last_error is None

    second = await manager.process_audio_turn(session.voice_session_id, clip)
    assert second.interrupted is False
    assert second.playback_completed is True
    assert session.state == VoiceSessionState.IDLE


@pytest.mark.asyncio
async def test_stt_error_tts_error_mic_missing_and_recovery_via_restart() -> None:
    clip = AudioClip(wav_bytes=generate_pcm_wav(duration_seconds=1.0, amplitude=0.25))

    # 1. Missing microphone during listen_and_respond.
    mic_missing_mgr, _ = _make_manager(audio_input=FakeAudioInput(has_mic=False))
    s_mic = mic_missing_mgr.create_session()
    with pytest.raises(MicrophoneNotFoundError):
        await mic_missing_mgr.listen_and_respond(s_mic.voice_session_id)
    assert s_mic.state == VoiceSessionState.ERROR

    # 2. STT failure -> ERROR -> restart -> recovery.
    stt = FakeSTTEngine(fail_with=STTError("whisper model crashed"))
    mgr, _ = _make_manager(stt=stt)
    s = mgr.create_session()
    with pytest.raises(STTError, match="whisper model crashed"):
        await mgr.process_audio_turn(s.voice_session_id, clip)
    assert s.state == VoiceSessionState.ERROR

    stt.fail_with = None
    await mgr.restart_session(s.voice_session_id)
    ok_turn = await mgr.process_audio_turn(s.voice_session_id, clip)
    assert ok_turn.playback_completed is True

    # 3. TTS failure -> ERROR -> restart.
    tts = FakeTTSEngine(fail_with=TTSError("voice synthesis error"))
    mgr_tts, _ = _make_manager(tts=tts)
    s_tts = mgr_tts.create_session()
    with pytest.raises(TTSError, match="voice synthesis error"):
        await mgr_tts.process_audio_turn(s_tts.voice_session_id, clip)
    assert s_tts.state == VoiceSessionState.ERROR

    # 4. Audio output device error -> ERROR.
    mgr_out, _ = _make_manager(output=FakeAudioOutput(fail_with=AudioDeviceError("no sink")))
    s_out = mgr_out.create_session()
    with pytest.raises(AudioDeviceError, match="no sink"):
        await mgr_out.process_audio_turn(s_out.voice_session_id, clip)
    assert s_out.state == VoiceSessionState.ERROR
