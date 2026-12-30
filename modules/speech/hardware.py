from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

from modules.speech.exceptions import SpeechMemoryError


@dataclass(frozen=True)
class SpeechMemoryBudget:
    available_ram_mb: int | None
    free_vram_mb: int | None


def read_available_ram_mb() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        return None
    return None


def read_free_vram_mb() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if completed.returncode != 0:
            return None
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        return int(float(lines[0])) if lines else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class SpeechMemoryGuard:
    """Prevents loading heavy STT/TTS models into GPU VRAM or RAM unsafely.

    Tuned for 16 GB RAM and RTX 4050 6 GB VRAM where qwen3:8b occupies ~5.2 GB VRAM.
    """

    def __init__(
        self,
        *,
        vram_headroom_mb: int = 1536,
        ram_headroom_mb: int = 1024,
    ) -> None:
        self.vram_headroom_mb = vram_headroom_mb
        self.ram_headroom_mb = ram_headroom_mb

    def snapshot(self) -> SpeechMemoryBudget:
        return SpeechMemoryBudget(
            available_ram_mb=read_available_ram_mb(),
            free_vram_mb=read_free_vram_mb(),
        )

    def select_device(
        self,
        *,
        required_ram_mb: int,
        required_vram_mb: int = 0,
        prefer_gpu: bool = False,
        require_gpu: bool = False,
        budget: SpeechMemoryBudget | None = None,
    ) -> str:
        snap = budget or self.snapshot()

        if prefer_gpu or require_gpu:
            has_vram = (
                snap.free_vram_mb is not None
                and snap.free_vram_mb >= (required_vram_mb + self.vram_headroom_mb)
            )
            if has_vram:
                return "cuda"
            if require_gpu:
                raise SpeechMemoryError(
                    f"Insufficient GPU VRAM ({snap.free_vram_mb} MB free; "
                    f"need {required_vram_mb + self.vram_headroom_mb} MB)"
                )

        if (
            snap.available_ram_mb is not None
            and snap.available_ram_mb < (required_ram_mb + self.ram_headroom_mb)
        ):
            raise SpeechMemoryError(
                f"Insufficient system RAM ({snap.available_ram_mb} MB free; "
                f"need {required_ram_mb + self.ram_headroom_mb} MB)"
            )

        return "cpu"
