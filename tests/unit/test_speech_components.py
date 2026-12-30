from types import SimpleNamespace

import pytest

from modules.speech import (
    AudioClip,
    AudioDeviceError,
    AudioQualityError,
    AudioTooLongError,
    AudioTooShortError,
    AudioValidator,
    EspeakNGTTSEngine,
    FasterWhisperSTTEngine,
    HybridTTSEngine,
    MicrophoneNotFoundError,
    PipeWireAudioInput,
    PipeWireAudioOutput,
    PiperTTSEngine,
    STTError,
    SilenceDetectedError,
    SpeechMemoryBudget,
    SpeechMemoryError,
    SpeechMemoryGuard,
    TTSError,
    TranscriptWakeWordDetector,
    generate_pcm_wav,
    inspect_wav_audio,
)


def test_audio_validator_silence_short_long_and_poor_quality() -> None:
    validator = AudioValidator(
        min_duration_seconds=0.25,
        max_duration_seconds=10.0,
        silence_rms_threshold=0.005,
        max_clipping_ratio=0.25,
        min_sample_rate=8000,
    )

    # Valid speech-like sine wave passes cleanly.
    good_wav = generate_pcm_wav(duration_seconds=1.0, sample_rate=16000, amplitude=0.25)
    metrics = validator.validate(AudioClip(wav_bytes=good_wav))
    assert metrics.is_silence is False
    assert metrics.is_too_short is False
    assert metrics.is_too_long is False
    assert metrics.is_poor_quality is False
    assert metrics.duration_seconds == 1.0

    # Silence rejected.
    silent_wav = generate_pcm_wav(duration_seconds=1.0, amplitude=0.0)
    with pytest.raises(SilenceDetectedError):
        validator.validate(AudioClip(wav_bytes=silent_wav))

    # Too short rejected.
    short_wav = generate_pcm_wav(duration_seconds=0.08, amplitude=0.3)
    with pytest.raises(AudioTooShortError):
        validator.validate(AudioClip(wav_bytes=short_wav))

    # Too long rejected.
    long_wav = generate_pcm_wav(duration_seconds=12.0, sample_rate=8000, amplitude=0.2)
    with pytest.raises(AudioTooLongError):
        validator.validate(AudioClip(wav_bytes=long_wav))

    # Severely clipped / low sample rate / corrupted bytes rejected as poor quality.
    clipped_wav = generate_pcm_wav(duration_seconds=1.0, amplitude=5.0)
    with pytest.raises(AudioQualityError, match="clipping"):
        validator.validate(AudioClip(wav_bytes=clipped_wav))

    low_sr_wav = generate_pcm_wav(duration_seconds=1.0, sample_rate=4000, amplitude=0.2)
    with pytest.raises(AudioQualityError, match="sample rate"):
        validator.validate(AudioClip(wav_bytes=low_sr_wav))

    with pytest.raises(AudioQualityError, match="RIFF/WAVE"):
        validator.validate(AudioClip(wav_bytes=b"not a wav file"))


def test_speech_memory_guard_protects_6gb_vram_and_ram() -> None:
    guard = SpeechMemoryGuard(vram_headroom_mb=1536, ram_headroom_mb=1024)

    # RTX 4050 6 GB with qwen3:8b loaded (~600 MB VRAM free, 5600 MB RAM free) -> chooses CPU.
    tight_gpu = SpeechMemoryBudget(available_ram_mb=5600, free_vram_mb=600)
    assert (
        guard.select_device(
            required_ram_mb=900,
            required_vram_mb=1400,
            prefer_gpu=True,
            budget=tight_gpu,
        )
        == "cpu"
    )

    # Strict GPU requirement raises SpeechMemoryError when VRAM is insufficient.
    with pytest.raises(SpeechMemoryError, match="VRAM"):
        guard.select_device(
            required_ram_mb=900,
            required_vram_mb=1400,
            require_gpu=True,
            budget=tight_gpu,
        )

    # Low RAM raises SpeechMemoryError instead of risking OOM.
    low_ram = SpeechMemoryBudget(available_ram_mb=800, free_vram_mb=200)
    with pytest.raises(SpeechMemoryError, match="RAM"):
        guard.select_device(required_ram_mb=900, budget=low_ram)


@pytest.mark.asyncio
async def test_wake_word_leon_multilingual_detection() -> None:
    detector = TranscriptWakeWordDetector()

    for phrase, expected_cmd in (
        ("Леон, какая сегодня погода?", "какая сегодня погода?"),
        ("Привет, Леон! Расскажи про Python.", "Расскажи про Python."),
        ("Сәлем, Леон, уақыт қанша?", "уақыт қанша?"),
        ("Hey Leon, summarize my notes.", "summarize my notes."),
        ("레온, 오늘 일정 알려줘.", "오늘 일정 알려줘."),
        ("里昂，请帮我查一下资料。", "请帮我查一下资料。"),
    ):
        res = detector.detect_in_text(phrase)
        assert res.detected is True, f"Wake word missed in: {phrase}"
        assert res.command_text == expected_cmd

    no_wake = detector.detect_in_text("Просто обычное предложение без обращения.")
    assert no_wake.detected is False


@pytest.mark.asyncio
async def test_missing_microphone_and_unavailable_audio_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unavailable capture binary -> AudioDeviceError.
    missing_in = PipeWireAudioInput(preferred_binary="nonexistent_recorder_bin")
    assert missing_in.is_available() is False
    with pytest.raises(AudioDeviceError):
        await missing_in.capture(1.0)

    # Available binary but no microphone present -> MicrophoneNotFoundError.
    no_mic_in = PipeWireAudioInput()
    monkeypatch.setattr(no_mic_in, "is_available", lambda: True)
    monkeypatch.setattr(no_mic_in, "_resolve_binary", lambda: "pw-record")
    monkeypatch.setattr(no_mic_in, "has_microphone", lambda: False)
    with pytest.raises(MicrophoneNotFoundError):
        await no_mic_in.capture(1.0)

    # Unavailable playback binary -> AudioDeviceError.
    missing_out = PipeWireAudioOutput(preferred_binary="nonexistent_player_bin")
    assert missing_out.is_available() is False
    good_wav = generate_pcm_wav(duration_seconds=0.5, amplitude=0.2)
    from modules.speech import SynthesizedAudio

    with pytest.raises(AudioDeviceError):
        await missing_out.play(
            SynthesizedAudio(
                wav_bytes=good_wav,
                language="en",
                engine="test",
                voice="en",
                sample_rate=16000,
                duration_seconds=0.5,
            )
        )


@pytest.mark.asyncio
async def test_faster_whisper_adapter_with_injected_model_and_errors() -> None:
    class FakeWhisperModel:
        def __init__(self, *, fail: bool = False, empty: bool = False) -> None:
            self.fail = fail
            self.empty = empty

        def transcribe(self, audio_file, *, language=None, vad_filter=True):
            if self.fail:
                raise RuntimeError("decoder error")
            if self.empty:
                return [], SimpleNamespace(language="en", language_probability=0.9)
            return (
                [SimpleNamespace(text="Привет, Леон!")],
                SimpleNamespace(language=language or "ru", language_probability=0.96),
            )

    wav = generate_pcm_wav(duration_seconds=1.0, amplitude=0.25)
    clip = AudioClip(wav_bytes=wav)

    engine = FasterWhisperSTTEngine(model_instance=FakeWhisperModel())
    assert engine.is_available() is True
    result = await engine.transcribe(clip)
    assert result.text == "Привет, Леон!"
    assert result.detected_language == "ru"
    assert result.confidence == 0.96

    failing = FasterWhisperSTTEngine(model_instance=FakeWhisperModel(fail=True))
    with pytest.raises(STTError, match="decoder error"):
        await failing.transcribe(clip)

    empty_stt = FasterWhisperSTTEngine(model_instance=FakeWhisperModel(empty=True))
    with pytest.raises(STTError, match="empty transcript"):
        await empty_stt.transcribe(clip)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("ru", "Привет, я Леон, ваш персональный помощник."),
        ("kk", "Сәлем, мен Леон, сенің көмекшіңмін."),
        ("en", "Hello, I am LEON, your personal AI companion."),
        ("ko", "안녕하세요, 저는 레온입니다."),
        ("zh", "你好，我是莱昂，你的个人助手。"),
    ],
)
async def test_real_espeak_ng_audio_synthesis_all_five_languages(
    lang: str,
    text: str,
) -> None:
    """Real audio test using preinstalled Fedora espeak-ng across ru/kk/en/ko/zh."""
    engine = EspeakNGTTSEngine()
    if not engine.is_available():
        pytest.skip("espeak-ng binary is not installed")

    audio = await engine.synthesize(text, language=lang)
    assert audio.engine == "espeak-ng"
    assert audio.language == lang
    assert audio.wav_bytes.startswith(b"RIFF")
    assert audio.duration_seconds > 0.2

    # Inspect synthesized WAV to confirm genuine non-silent audible speech energy.
    metrics = inspect_wav_audio(
        audio.wav_bytes,
        min_duration_seconds=0.1,
        max_duration_seconds=30.0,
        silence_rms_threshold=0.005,
    )
    assert metrics.is_silence is False
    assert metrics.rms_level > 0.01


@pytest.mark.asyncio
async def test_hybrid_tts_falls_back_when_piper_unavailable_and_rejects_empty() -> None:
    hybrid = HybridTTSEngine(
        primary=PiperTTSEngine(voice_models={}),
        fallback=EspeakNGTTSEngine(),
    )
    if not hybrid.is_available():
        pytest.skip("No TTS engine available")

    audio = await hybrid.synthesize("Hello from hybrid TTS", language="en")
    assert audio.engine == "espeak-ng"
    assert audio.duration_seconds > 0.1

    with pytest.raises(TTSError, match="empty"):
        await hybrid.synthesize("   ", language="en")
