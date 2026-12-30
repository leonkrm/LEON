import asyncio
from pathlib import Path
import shutil
import tempfile
from typing import Protocol, runtime_checkable

from modules.speech.exceptions import (
    AudioDeviceError,
    PlaybackInterruptedError,
)
from modules.speech.models import SynthesizedAudio


@runtime_checkable
class AudioOutputBackend(Protocol):
    """Interface for interruptible audio playback backends."""

    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def is_playing(self) -> bool: ...

    async def play(self, audio: SynthesizedAudio) -> bool: ...

    async def stop(self) -> bool: ...


class PipeWireAudioOutput:
    """Fedora / GNOME Wayland PipeWire audio playback with instant interruption."""

    def __init__(self, *, preferred_binary: str | None = None) -> None:
        self._preferred_binary = preferred_binary
        self._active_proc: asyncio.subprocess.Process | None = None
        self._interrupted = False

    def _resolve_binary(self) -> str | None:
        candidates = (
            (self._preferred_binary,)
            if self._preferred_binary
            else ("pw-play", "paplay", "aplay")
        )
        for binary in candidates:
            if binary and shutil.which(binary):
                return binary
        return None

    @property
    def backend_name(self) -> str:
        return self._resolve_binary() or "unavailable"

    def is_available(self) -> bool:
        return self._resolve_binary() is not None

    def is_playing(self) -> bool:
        return self._active_proc is not None and self._active_proc.returncode is None

    async def stop(self) -> bool:
        proc = self._active_proc
        if proc is None or proc.returncode is not None:
            return False

        self._interrupted = True
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
        return True

    async def play(self, audio: SynthesizedAudio) -> bool:
        binary = self._resolve_binary()
        if binary is None:
            raise AudioDeviceError(
                "No supported audio playback backend found (pw-play/paplay/aplay)"
            )

        if self.is_playing():
            await self.stop()

        self._interrupted = False
        with tempfile.TemporaryDirectory(prefix="leon_tts_play_") as tmp_dir:
            wav_path = Path(tmp_dir) / "speech.wav"
            wav_path.write_bytes(audio.wav_bytes)

            try:
                proc = await asyncio.create_subprocess_exec(
                    binary,
                    str(wav_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as error:
                raise AudioDeviceError(
                    f"Failed to launch audio playback ({binary}): {error}"
                ) from error

            self._active_proc = proc
            try:
                _, stderr_bytes = await proc.communicate()
            finally:
                self._active_proc = None

            if self._interrupted:
                raise PlaybackInterruptedError("Audio playback was interrupted")

            if proc.returncode != 0:
                detail = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise AudioDeviceError(
                    f"Audio playback failed ({binary}, exit={proc.returncode}): {detail}"
                )

            return True
