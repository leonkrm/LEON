from dataclasses import dataclass

from core.hardware import read_available_ram_mb, read_free_vram_mb


@dataclass(frozen=True)
class MemorySnapshot:
    available_ram_mb: int | None
    free_vram_mb: int | None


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
