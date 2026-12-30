from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess


@dataclass(frozen=True)
class MemorySnapshot:
    available_ram_mb: int | None
    free_vram_mb: int | None


def read_available_ram_mb() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) // 1024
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
        if not lines:
            return None
        return int(float(lines[0]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class HardwareMemoryGuard:
    """Checks available RAM and GPU VRAM before permitting GPU embedding loads."""

    def __init__(
        self,
        *,
        vram_headroom_mb: int = 1024,
        ram_headroom_mb: int = 1024,
    ) -> None:
        self.vram_headroom_mb = vram_headroom_mb
        self.ram_headroom_mb = ram_headroom_mb

    def snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            available_ram_mb=read_available_ram_mb(),
            free_vram_mb=read_free_vram_mb(),
        )

    def can_use_gpu(
        self,
        required_vram_mb: int,
        *,
        snapshot: MemorySnapshot | None = None,
    ) -> bool:
        snap = snapshot or self.snapshot()
        if snap.free_vram_mb is None:
            return False
        return snap.free_vram_mb >= (required_vram_mb + self.vram_headroom_mb)

    def can_use_ram(
        self,
        required_ram_mb: int,
        *,
        snapshot: MemorySnapshot | None = None,
    ) -> bool:
        snap = snapshot or self.snapshot()
        if snap.available_ram_mb is None:
            return True
        return snap.available_ram_mb >= (required_ram_mb + self.ram_headroom_mb)
