from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
import subprocess
import time
import tracemalloc


class LabResourceLimitError(RuntimeError):
    """Raised when an experiment would breach safe RAM or VRAM bounds."""


@dataclass(frozen=True)
class HardwareLimits:
    """Safety ceilings tuned for 16 GB RAM / RTX 4050 6 GB VRAM."""

    min_free_ram_mb: int = 1024
    max_process_rss_mb: int = 4096
    max_vram_used_mb: int = 4800
    max_corpus_bytes: int = 20 * 1024 * 1024  # 20 MB ceiling for small lab runs


@dataclass(frozen=True)
class ResourceSnapshot:
    process_rss_mb: float
    available_ram_mb: int
    vram_used_mb: int | None
    vram_free_mb: int | None
    vram_total_mb: int | None


@dataclass(frozen=True)
class ResourceMetrics:
    elapsed_ms: float
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    python_heap_peak_mb: float
    available_ram_after_mb: int
    vram_used_before_mb: int | None
    vram_used_after_mb: int | None
    vram_free_after_mb: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def measure_process_rss_mb() -> float:
    status = Path("/proc/self/status")
    if status.exists():
        try:
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
        except (OSError, ValueError):
            pass
    return 0.0


def measure_available_ram_mb() -> int:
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


def measure_vram_mb() -> tuple[int | None, int | None, int | None]:
    """Return (used_mb, free_mb, total_mb) from nvidia-smi, or (None, None, None)."""
    if shutil.which("nvidia-smi") is None:
        return None, None, None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [int(float(p.strip())) for p in first.split(",")]
            if len(parts) == 3:
                return parts[0], parts[1], parts[2]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None, None, None


def capture_resource_snapshot() -> ResourceSnapshot:
    vram_used, vram_free, vram_total = measure_vram_mb()
    return ResourceSnapshot(
        process_rss_mb=measure_process_rss_mb(),
        available_ram_mb=measure_available_ram_mb(),
        vram_used_mb=vram_used,
        vram_free_mb=vram_free,
        vram_total_mb=vram_total,
    )


class MemoryBudgetGuard:
    """Prevents lab experiments from exhausting host RAM or GPU VRAM."""

    def __init__(self, limits: HardwareLimits | None = None) -> None:
        self.limits = limits or HardwareLimits()

    def check_corpus_size(self, num_bytes: int) -> None:
        if num_bytes > self.limits.max_corpus_bytes:
            raise LabResourceLimitError(
                f"Corpus size ({num_bytes} bytes) exceeds safe lab limit "
                f"({self.limits.max_corpus_bytes} bytes)"
            )

    def check_system_memory(
        self,
        *,
        snapshot: ResourceSnapshot | None = None,
        require_gpu: bool = False,
    ) -> ResourceSnapshot:
        snap = snapshot or capture_resource_snapshot()
        if snap.available_ram_mb < self.limits.min_free_ram_mb:
            raise LabResourceLimitError(
                f"Available RAM ({snap.available_ram_mb} MB) below safety floor "
                f"({self.limits.min_free_ram_mb} MB)"
            )
        if snap.process_rss_mb > self.limits.max_process_rss_mb:
            raise LabResourceLimitError(
                f"Process RSS ({snap.process_rss_mb} MB) exceeds safety ceiling "
                f"({self.limits.max_process_rss_mb} MB)"
            )
        if require_gpu:
            if snap.vram_used_mb is None:
                raise LabResourceLimitError("GPU VRAM telemetry unavailable")
            if snap.vram_used_mb > self.limits.max_vram_used_mb:
                raise LabResourceLimitError(
                    f"GPU VRAM used ({snap.vram_used_mb} MB) exceeds ceiling "
                    f"({self.limits.max_vram_used_mb} MB)"
                )
        return snap


class ResourceTracker:
    """Context manager measuring runtime, RAM delta, Python heap peak, and VRAM."""

    def __init__(self) -> None:
        self.metrics: ResourceMetrics | None = None
        self._start_time: float = 0.0
        self._before: ResourceSnapshot | None = None
        self._started_tracemalloc: bool = False

    def __enter__(self) -> "ResourceTracker":
        self._before = capture_resource_snapshot()
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracemalloc = True
        else:
            tracemalloc.reset_peak()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed_ms = round((time.perf_counter() - self._start_time) * 1000.0, 3)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if self._started_tracemalloc:
            tracemalloc.stop()
        after = capture_resource_snapshot()
        before = self._before or after
        self.metrics = ResourceMetrics(
            elapsed_ms=elapsed_ms,
            rss_before_mb=before.process_rss_mb,
            rss_after_mb=after.process_rss_mb,
            rss_delta_mb=round(after.process_rss_mb - before.process_rss_mb, 2),
            python_heap_peak_mb=round(peak_bytes / (1024.0 * 1024.0), 4),
            available_ram_after_mb=after.available_ram_mb,
            vram_used_before_mb=before.vram_used_mb,
            vram_used_after_mb=after.vram_used_mb,
            vram_free_after_mb=after.vram_free_mb,
        )
