import asyncio
import importlib.util
import io
from typing import Any, Protocol, runtime_checkable

from modules.speech.audio_utils import AudioValidator
from modules.speech.exceptions import STTError
from modules.speech.hardware import SpeechMemoryGuard
from modules.speech.models import AudioClip, TranscriptionResult


WHISPER_MODEL_RAM_MB: dict[str, int] = {
    "tiny": 250,
    "base": 400,
    "small": 900,
    "medium": 2200,
}

WHISPER_MODEL_VRAM_MB: dict[str, int] = {
    "tiny": 400,
    "base": 600,
    "small": 1400,
    "medium": 3200,
}


@runtime_checkable
class STTEngine(Protocol):
    """Unified Speech-to-Text engine contract."""

    @property
    def engine_name(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def supported_languages(self) -> tuple[str, ...]: ...

    def is_available(self) -> bool: ...

    async def transcribe(
        self,
        audio: AudioClip,
        *,
        language_hint: str | None = None,
    ) -> TranscriptionResult: ...


class FasterWhisperSTTEngine:
    """Memory-guarded local faster-whisper (CTranslate2) STT adapter.

    Defaults to CPU int8 execution so it never contends with qwen3:8b on a
    6 GB VRAM GPU unless sufficient free VRAM is verified by SpeechMemoryGuard.
    """

    def __init__(
        self,
        *,
        model_size: str = "small",
        prefer_gpu: bool = False,
        require_gpu: bool = False,
        memory_guard: SpeechMemoryGuard | None = None,
        validator: AudioValidator | None = None,
        model_instance: Any | None = None,
    ) -> None:
        self.model_size = model_size
        self.prefer_gpu = prefer_gpu
        self.require_gpu = require_gpu
        self.memory_guard = memory_guard or SpeechMemoryGuard()
        self.validator = validator or AudioValidator()
        self._model: Any | None = model_instance
        self._device = "cpu"

    @property
    def engine_name(self) -> str:
        return f"faster-whisper:{self.model_size}"

    @property
    def device(self) -> str:
        return self._device

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("ru", "kk", "en", "ko", "zh")

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        return importlib.util.find_spec("faster_whisper") is not None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        required_ram = WHISPER_MODEL_RAM_MB.get(self.model_size, 1000)
        required_vram = WHISPER_MODEL_VRAM_MB.get(self.model_size, 1500)
        self._device = self.memory_guard.select_device(
            required_ram_mb=required_ram,
            required_vram_mb=required_vram,
            prefer_gpu=self.prefer_gpu,
            require_gpu=self.require_gpu,
        )

        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise STTError(
                "faster-whisper is not installed in this environment. "
                "Install it optionally or configure another STTEngine."
            ) from error

        compute_type = "float16" if self._device == "cuda" else "int8"
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self._device,
                compute_type=compute_type,
            )
        except Exception as error:
            raise STTError(
                f"Failed to load faster-whisper model '{self.model_size}': {error}"
            ) from error

        return self._model

    def _transcribe_sync(
        self,
        audio: AudioClip,
        *,
        language_hint: str | None,
    ) -> TranscriptionResult:
        metrics = self.validator.validate(audio)
        model = self._load_model()

        lang_arg = (
            language_hint
            if (language_hint and language_hint.strip().lower() != "auto")
            else None
        )

        try:
            segments, info = model.transcribe(
                io.BytesIO(audio.wav_bytes),
                language=lang_arg,
                vad_filter=True,
            )
            text = " ".join(
                seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
            ).strip()
        except Exception as error:
            raise STTError(f"STT transcription failed: {error}") from error

        if not text:
            raise STTError("STT produced an empty transcript")

        detected_lang = getattr(info, "language", None)
        confidence = float(getattr(info, "language_probability", 0.0) or 0.0)

        return TranscriptionResult(
            text=text,
            detected_language=str(detected_lang).lower() if detected_lang else None,
            confidence=round(confidence, 4),
            engine=self.engine_name,
            duration_seconds=metrics.duration_seconds,
            warnings=metrics.warnings,
        )

    async def transcribe(
        self,
        audio: AudioClip,
        *,
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        return await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            language_hint=language_hint,
        )
