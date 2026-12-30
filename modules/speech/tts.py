import asyncio
from pathlib import Path
import shutil
import tempfile
from typing import Protocol, runtime_checkable

from modules.speech.audio_utils import inspect_wav_audio
from modules.speech.exceptions import TTSError
from modules.speech.hardware import SpeechMemoryGuard
from modules.speech.models import SynthesizedAudio


ESPEAK_VOICE_MAP: dict[str, str] = {
    "ru": "ru",
    "kk": "kk",
    "en": "en",
    "ko": "ko",
    "zh": "cmn",
}


@runtime_checkable
class TTSEngine(Protocol):
    """Unified Text-to-Speech engine contract."""

    @property
    def engine_name(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def supported_languages(self) -> tuple[str, ...]: ...

    def is_available(self) -> bool: ...

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        speed: float = 1.0,
    ) -> SynthesizedAudio: ...


class EspeakNGTTSEngine:
    """Zero-VRAM, low-latency local TTS using system espeak-ng (Fedora 45).

    Supports ru, kk, en, ko, and zh (cmn) offline out of the box without
    downloading neural weights.
    """

    def __init__(
        self,
        *,
        binary: str = "espeak-ng",
        voice_map: dict[str, str] | None = None,
    ) -> None:
        self._binary = binary
        self._voice_map = dict(voice_map or ESPEAK_VOICE_MAP)

    @property
    def engine_name(self) -> str:
        return "espeak-ng"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return tuple(self._voice_map.keys())

    def is_available(self) -> bool:
        return shutil.which(self._binary) is not None

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        speed: float = 1.0,
    ) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Cannot synthesize empty text")
        if speed <= 0.25 or speed > 3.0:
            raise TTSError("speed must be between 0.25 and 3.0")

        binary_path = shutil.which(self._binary)
        if binary_path is None:
            raise TTSError(f"TTS binary '{self._binary}' is not installed")

        lang_code = language.strip().lower()
        if lang_code == "auto":
            lang_code = "en"
        voice = self._voice_map.get(lang_code, self._voice_map.get("en", "en"))
        wpm = max(80, min(350, int(round(165 * speed))))

        with tempfile.TemporaryDirectory(prefix="leon_espeak_") as tmp_dir:
            wav_path = Path(tmp_dir) / "out.wav"
            argv = [
                binary_path,
                "-v",
                voice,
                "-s",
                str(wpm),
                "-w",
                str(wav_path),
                "--",
                cleaned,
            ]
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=15.0,
                )
            except asyncio.TimeoutError as error:
                raise TTSError("espeak-ng synthesis timed out") from error
            except OSError as error:
                raise TTSError(f"Failed to execute espeak-ng: {error}") from error

            if proc.returncode != 0 or not wav_path.exists():
                detail = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise TTSError(
                    f"espeak-ng synthesis failed (exit={proc.returncode}): {detail}"
                )

            wav_bytes = wav_path.read_bytes()
            if not wav_bytes:
                raise TTSError("espeak-ng returned empty WAV output")

        metrics = inspect_wav_audio(
            wav_bytes,
            min_duration_seconds=0.01,
            max_duration_seconds=600.0,
            silence_rms_threshold=0.0,
        )
        return SynthesizedAudio(
            wav_bytes=wav_bytes,
            language=lang_code,
            engine=self.engine_name,
            voice=voice,
            sample_rate=metrics.sample_rate,
            duration_seconds=metrics.duration_seconds,
        )


class PiperTTSEngine:
    """CPU-only ONNX neural TTS adapter for Piper voice models.

    Checks SpeechMemoryGuard and configured voice .onnx files; gracefully
    reports unavailability when a language voice model has not been downloaded.
    """

    def __init__(
        self,
        *,
        voice_models: dict[str, Path | str] | None = None,
        binary: str = "piper",
        memory_guard: SpeechMemoryGuard | None = None,
    ) -> None:
        self._voice_models = {
            lang.strip().lower(): Path(path)
            for lang, path in (voice_models or {}).items()
        }
        self._binary = binary
        self.memory_guard = memory_guard or SpeechMemoryGuard()

    @property
    def engine_name(self) -> str:
        return "piper"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return tuple(
            lang
            for lang, model_path in self._voice_models.items()
            if model_path.exists()
        )

    def is_available(self) -> bool:
        return (
            shutil.which(self._binary) is not None
            and len(self.supported_languages) > 0
        )

    def has_voice(self, language: str) -> bool:
        model_path = self._voice_models.get(language.strip().lower())
        return model_path is not None and model_path.exists()

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        speed: float = 1.0,
    ) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Cannot synthesize empty text")

        binary_path = shutil.which(self._binary)
        if binary_path is None:
            raise TTSError("Piper CLI is not installed")

        lang_code = language.strip().lower()
        model_path = self._voice_models.get(lang_code)
        if model_path is None or not model_path.exists():
            raise TTSError(f"Piper voice model not configured for language '{lang_code}'")

        self.memory_guard.select_device(required_ram_mb=200, prefer_gpu=False)

        with tempfile.TemporaryDirectory(prefix="leon_piper_") as tmp_dir:
            wav_path = Path(tmp_dir) / "out.wav"
            argv = [
                binary_path,
                "--model",
                str(model_path),
                "--length-scale",
                f"{1.0 / max(0.25, speed):.2f}",
                "--output_file",
                str(wav_path),
            ]
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(cleaned.encode("utf-8")),
                    timeout=30.0,
                )
            except asyncio.TimeoutError as error:
                raise TTSError("Piper synthesis timed out") from error
            except OSError as error:
                raise TTSError(f"Failed to execute piper: {error}") from error

            if proc.returncode != 0 or not wav_path.exists():
                detail = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise TTSError(f"Piper synthesis failed: {detail}")

            wav_bytes = wav_path.read_bytes()

        metrics = inspect_wav_audio(
            wav_bytes,
            min_duration_seconds=0.01,
            max_duration_seconds=600.0,
            silence_rms_threshold=0.0,
        )
        return SynthesizedAudio(
            wav_bytes=wav_bytes,
            language=lang_code,
            engine=self.engine_name,
            voice=model_path.stem,
            sample_rate=metrics.sample_rate,
            duration_seconds=metrics.duration_seconds,
        )


class HybridTTSEngine:
    """Selects primary neural TTS when available for the language, else falls back cleanly."""

    def __init__(
        self,
        *,
        primary: TTSEngine | None = None,
        fallback: TTSEngine | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or EspeakNGTTSEngine()

    @property
    def engine_name(self) -> str:
        if self.primary is not None and self.primary.is_available():
            return f"hybrid({self.primary.engine_name}->{self.fallback.engine_name})"
        return self.fallback.engine_name

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        langs: list[str] = []
        for engine in (self.primary, self.fallback):
            if engine is None:
                continue
            for code in engine.supported_languages:
                if code not in langs:
                    langs.append(code)
        return tuple(langs)

    def is_available(self) -> bool:
        return (
            (self.primary is not None and self.primary.is_available())
            or self.fallback.is_available()
        )

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        speed: float = 1.0,
    ) -> SynthesizedAudio:
        if self.primary is not None and language in self.primary.supported_languages:
            try:
                return await self.primary.synthesize(
                    text,
                    language=language,
                    speed=speed,
                )
            except TTSError:
                pass

        return await self.fallback.synthesize(
            text,
            language=language,
            speed=speed,
        )
