"""Shared host RAM/VRAM probing utilities for LEON Core and modules.

Provides a single canonical implementation for inspecting Linux `/proc/meminfo`
and NVIDIA GPU free VRAM via `nvidia-smi` without raising on missing tools or
unavailable hardware.
"""

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess


@dataclass(frozen=True)
class HardwareMemorySnapshot:
    available_ram_mb: int | None
    free_vram_mb: int | None
    total_ram_mb: int | None = None


def read_meminfo_mb() -> dict[str, int]:
    """Read MemTotal and MemAvailable (in MiB) from `/proc/meminfo`."""
    result: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return result
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, value = line.split(":", 1)
                parts = value.strip().split()
                if parts:
                    result[key.lower() + "_mb"] = int(parts[0]) // 1024
    except (OSError, ValueError):
        return result
    return result


def read_available_ram_mb() -> int | None:
    """Return currently available system RAM in MiB, or None if unavailable."""
    return read_meminfo_mb().get("memavailable_mb")


def read_free_vram_mb(*, timeout: float = 2.0) -> int | None:
    """Return free GPU VRAM in MiB from `nvidia-smi`, or None if unavailable."""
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
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            return None
        lines = [
            line.strip()
            for line in completed.stdout.splitlines()
            if line.strip()
        ]
        if not lines:
            return None
        return int(float(lines[0]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def read_hardware_snapshot() -> HardwareMemorySnapshot:
    """Capture a point-in-time snapshot of system RAM and GPU VRAM."""
    mem = read_meminfo_mb()
    return HardwareMemorySnapshot(
        available_ram_mb=mem.get("memavailable_mb"),
        free_vram_mb=read_free_vram_mb(),
        total_ram_mb=mem.get("memtotal_mb"),
    )
