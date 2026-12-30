import asyncio
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Protocol, runtime_checkable

from modules.speech.exceptions import (
    AudioDeviceError,
    MicrophoneNotFoundError,
)
from modules.speech.models import AudioClip


@runtime_checkable
class AudioInputBackend(Protocol):
    """Interface for microphone / audio capture backends."""

    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def has_microphone(self) -> bool: ...

    async def capture(
        self,
        duration_seconds: float,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        cancel_event: asyncio.Event | None = None,
    ) -> AudioClip: ...


class PipeWireAudioInput:
    """Fedora / GNOME Wayland PipeWire audio capture backend with ALSA fallback.

    Uses fixed argv subprocess invocation (shell=False) and clean process
    termination for interruption.
    """

    def __init__(
        self,
        *,
        preferred_binary: str | None = None,
    ) -> None:
        self._preferred_binary = preferred_binary

    def _resolve_binary(self) -> str | None:
        candidates = (
            (self._preferred_binary,)
            if self._preferred_binary
            else ("pw-record", "parecord", "arecord")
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

    def has_microphone(self) -> bool:
        if not self.is_available():
            return False

        # Prefer checking ALSA capture devices when arecord is present.
        if shutil.which("arecord"):
            try:
                completed = subprocess.run(
                    ["arecord", "-l"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                return completed.returncode == 0 and "card " in completed.stdout.lower()
            except (OSError, subprocess.SubprocessError):
                return False

        return True

    async def capture(
        self,
        duration_seconds: float,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        cancel_event: asyncio.Event | None = None,
    ) -> AudioClip:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")

        binary = self._resolve_binary()
        if binary is None:
            raise AudioDeviceError(
                "No supported audio capture backend found (pw-record/parecord/arecord)"
            )
        if not self.has_microphone():
            raise MicrophoneNotFoundError("No microphone capture device detected")

        with tempfile.TemporaryDirectory(prefix="leon_mic_") as tmp_dir:
            wav_path = Path(tmp_dir) / "capture.wav"

            if binary == "pw-record":
                argv = [
                    binary,
                    "--rate",
                    str(sample_rate),
                    "--channels",
                    str(channels),
                    "--format",
                    "s16",
                    str(wav_path),
                ]
            elif binary == "parecord":
                argv = [
                    binary,
                    "--file-format=wav",
                    f"--rate={sample_rate}",
                    f"--channels={channels}",
                    str(wav_path),
                ]
            else:  # arecord
                argv = [
                    binary,
                    "-f",
                    "S16_LE",
                    "-r",
                    str(sample_rate),
                    "-c",
                    str(channels),
                    "-d",
                    str(max(1, int(round(duration_seconds)))),
                    str(wav_path),
                ]

            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as error:
                raise AudioDeviceError(
                    f"Failed to start audio capture ({binary}): {error}"
                ) from error

            try:
                if cancel_event is None:
                    await asyncio.sleep(duration_seconds)
                else:
                    try:
                        await asyncio.wait_for(
                            cancel_event.wait(),
                            timeout=duration_seconds,
                        )
                    except asyncio.TimeoutError:
                        pass
            finally:
                if proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()

            if not wav_path.exists() or wav_path.stat().st_size == 0:
                stderr_text = ""
                if proc.stderr is not None:
                    stderr_bytes = await proc.stderr.read()
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise AudioDeviceError(
                    f"Audio capture produced no data ({binary}): {stderr_text or 'device unavailable'}"
                )

            return AudioClip(
                wav_bytes=wav_path.read_bytes(),
                sample_rate=sample_rate,
                channels=channels,
                duration_seconds=duration_seconds,
                source=binary,
            )
