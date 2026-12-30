from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

from modules.vision.exceptions import VisionResourceLimitError
from modules.vision.types import ImageResourceLimits


@dataclass(frozen=True)
class VisionResourceSnapshot:
    available_ram_mb: int
    free_vram_mb: int | None


def _read_available_ram_mb() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
        except (OSError, ValueError):
            pass
    return 4096


def _read_free_vram_mb() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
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
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return int(float(first_line))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


class VisionResourceGuard:
    """Protects RAM/VRAM envelopes (e.g. 16 GB RAM / 6 GB VRAM) before vision inference."""

    def __init__(
        self,
        limits: ImageResourceLimits | None = None,
        *,
        snapshot_provider: Callable[[], VisionResourceSnapshot] | None = None,
    ) -> None:
        self.limits = limits or ImageResourceLimits()
        self._snapshot_provider = snapshot_provider

    def snapshot(self) -> VisionResourceSnapshot:
        if self._snapshot_provider is not None:
            return self._snapshot_provider()
        return VisionResourceSnapshot(
            available_ram_mb=_read_available_ram_mb(),
            free_vram_mb=_read_free_vram_mb(),
        )

    def check_inference_budget(
        self,
        *,
        estimated_ram_mb: int = 512,
        estimated_vram_mb: int = 0,
        require_gpu: bool = False,
    ) -> VisionResourceSnapshot:
        snap = self.snapshot()

        required_ram = max(self.limits.min_free_ram_mb, estimated_ram_mb)
        if snap.available_ram_mb < required_ram:
            raise VisionResourceLimitError(
                f"Insufficient available RAM for vision model: "
                f"{snap.available_ram_mb} MB free, requires at least {required_ram} MB"
            )

        if require_gpu:
            if snap.free_vram_mb is None:
                raise VisionResourceLimitError(
                    "GPU VRAM unavailable for vision inference requiring GPU"
                )
            required_vram = max(self.limits.min_free_vram_mb, estimated_vram_mb)
            if snap.free_vram_mb < required_vram:
                raise VisionResourceLimitError(
                    f"Insufficient free GPU VRAM for vision model: "
                    f"{snap.free_vram_mb} MB free, requires at least {required_vram} MB"
                )

        return snap
