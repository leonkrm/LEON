from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ImageFormat(str, Enum):
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"


FORMAT_MIME_TYPES: dict[ImageFormat, str] = {
    ImageFormat.PNG: "image/png",
    ImageFormat.JPEG: "image/jpeg",
    ImageFormat.WEBP: "image/webp",
}


@dataclass(frozen=True)
class ImageResourceLimits:
    """Resource and safety boundaries for image loading and vision inference."""

    max_file_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_width: int = 4096
    max_height: int = 4096
    max_pixels: int = 16_777_216  # 16 MP (anti-decompression-bomb guard)
    min_free_ram_mb: int = 1024
    min_free_vram_mb: int = 1200
    max_inference_timeout_seconds: float = 90.0

    def __post_init__(self) -> None:
        if self.max_file_size_bytes < 1024:
            raise ValueError("max_file_size_bytes must be at least 1024")
        if self.max_width < 16 or self.max_height < 16:
            raise ValueError("max_width and max_height must be at least 16")
        if self.max_pixels < 256:
            raise ValueError("max_pixels must be at least 256")
        if self.max_inference_timeout_seconds <= 0:
            raise ValueError("max_inference_timeout_seconds must be positive")


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    format: ImageFormat
    mime_type: str
    mode: str
    size_bytes: int
    sha256: str
    filename: str | None = None
    aspect_ratio: float = 1.0
    orientation: str = "square"


@dataclass(frozen=True)
class LoadedImage:
    raw_bytes: bytes
    metadata: ImageMetadata
    source: str = "bytes"


@dataclass(frozen=True)
class VisualFeatures:
    dominant_colors: tuple[str, ...]
    mean_rgb: tuple[float, float, float]
    brightness: float
    contrast: float
    aspect_ratio: float
    orientation: str
    has_alpha: bool
    tags: tuple[str, ...] = ()
    model_features: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageDescription:
    summary: str
    details: tuple[str, ...] = ()
    objects_mentioned: tuple[str, ...] = ()
    text_in_image: str | None = None
    model: str = "unknown"
    provider: str = "unknown"
    language: str = "auto"


@dataclass(frozen=True)
class VisionAnalysisResult:
    metadata: ImageMetadata
    features: VisualFeatures
    description: ImageDescription
    conversation_context: str
    warnings: tuple[str, ...] = ()


# --- Reusable Future CV / Video / Camera Contracts ---


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    normalized: bool = True

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("BoundingBox requires x2 >= x1 and y2 >= y1")
        if self.normalized and not (
            0.0 <= self.x1 <= 1.0
            and 0.0 <= self.y1 <= 1.0
            and 0.0 <= self.x2 <= 1.0
            and 0.0 <= self.y2 <= 1.0
        ):
            raise ValueError("Normalized BoundingBox coordinates must be in [0, 1]")


@dataclass(frozen=True)
class DetectedObject:
    label: str
    confidence: float
    bbox: BoundingBox
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionResult:
    objects: tuple[DetectedObject, ...]
    model: str
    latency_ms: float = 0.0
    frame_index: int | None = None


@dataclass(frozen=True)
class TrackedObject:
    track_id: str
    label: str
    confidence: float
    bbox: BoundingBox
    age_frames: int = 1
    velocity: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class TrackFrameResult:
    frame_index: int
    timestamp_ms: float
    tracks: tuple[TrackedObject, ...]


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    timestamp_ms: float
    width: int
    height: int
    format: str
    raw_bytes: bytes
    source_id: str


@dataclass(frozen=True)
class CameraStreamConfig:
    stream_id: str
    uri: str
    protocol: str = "rtsp"
    fps_limit: float = 5.0
    description: str = ""

    def __post_init__(self) -> None:
        if not self.stream_id.strip():
            raise ValueError("stream_id cannot be empty")
        if not self.uri.strip():
            raise ValueError("uri cannot be empty")
        if self.fps_limit <= 0:
            raise ValueError("fps_limit must be positive")
