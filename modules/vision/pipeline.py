from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import time
from typing import Any

from modules.vision.exceptions import CVPipelineError, CameraPermissionError
from modules.vision.types import (
    CameraStreamConfig,
    DetectionResult,
    LoadedImage,
    TrackFrameResult,
    VideoFrame,
)


# --- Video & Camera Contracts (Zero Coupling to External Retail Projects) ---


class VideoSource(ABC):
    """Abstract source for reading frames from offline video files."""

    @abstractmethod
    async def open(self) -> None:
        """Open video resource."""

    @abstractmethod
    async def read_frame(self) -> VideoFrame | None:
        """Return next frame, or None at end-of-stream."""

    @abstractmethod
    async def close(self) -> None:
        """Release video resource."""


@dataclass(frozen=True)
class CameraPermissionPolicy:
    """Strict default-deny access control for live camera & IP stream connections."""

    allow_camera_streams: bool = False
    allowed_stream_ids: frozenset[str] = field(default_factory=frozenset)
    allowed_uris: frozenset[str] = field(default_factory=frozenset)

    def authorize(self, config: CameraStreamConfig) -> None:
        if not self.allow_camera_streams:
            raise CameraPermissionError(
                f"Camera stream '{config.stream_id}' denied: live camera "
                "connections are disabled without explicit permission"
            )
        if (
            config.stream_id not in self.allowed_stream_ids
            and config.uri not in self.allowed_uris
        ):
            raise CameraPermissionError(
                f"Camera stream '{config.stream_id}' is not in the explicit "
                "authorized stream allowlist"
            )


class CameraStreamSource(ABC):
    """Permission-gated contract for future IP/local camera streams.

    Subclasses implement `_connect_stream`, `_read_stream_frame`, and
    `_disconnect_stream`, while `open()` enforces CameraPermissionPolicy first.
    """

    def __init__(
        self,
        config: CameraStreamConfig,
        *,
        policy: CameraPermissionPolicy | None = None,
    ) -> None:
        self.config = config
        self.policy = policy or CameraPermissionPolicy()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def open(self) -> None:
        self.policy.authorize(self.config)
        await self._connect_stream()
        self._connected = True

    async def read_frame(self) -> VideoFrame | None:
        if not self._connected:
            raise CameraPermissionError(
                f"Camera stream '{self.config.stream_id}' is not open/authorized"
            )
        return await self._read_stream_frame()

    async def close(self) -> None:
        if self._connected:
            await self._disconnect_stream()
            self._connected = False

    @abstractmethod
    async def _connect_stream(self) -> None:
        """Establish authorized stream connection."""

    @abstractmethod
    async def _read_stream_frame(self) -> VideoFrame | None:
        """Read next frame from authorized stream."""

    @abstractmethod
    async def _disconnect_stream(self) -> None:
        """Disconnect stream cleanly."""


# --- Object Detection, Tracking & Composable CV Pipeline Contracts ---


class ObjectDetector(ABC):
    """Contract for object detection models (images or video frames)."""

    @abstractmethod
    async def detect(self, target: LoadedImage | VideoFrame) -> DetectionResult:
        """Detect objects and bounding boxes."""


class ObjectTracker(ABC):
    """Contract for multi-object tracking across sequential frames."""

    @abstractmethod
    async def update(
        self,
        detections: DetectionResult,
        *,
        timestamp_ms: float,
    ) -> TrackFrameResult:
        """Update active object tracks from current frame detections."""

    @abstractmethod
    def reset(self) -> None:
        """Reset tracker state."""


@dataclass
class CVFrameContext:
    """Mutable per-frame envelope passed sequentially through CVPipeline stages."""

    frame: VideoFrame
    detections: DetectionResult | None = None
    tracks: TrackFrameResult | None = None
    annotations: dict[str, Any] = field(default_factory=dict)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


class CVPipelineStage(ABC):
    """Single composable processing stage inside a CVPipeline."""

    stage_name: str

    @abstractmethod
    async def process(self, context: CVFrameContext) -> CVFrameContext:
        """Process a frame context and return the updated context."""


class DetectionStage(CVPipelineStage):
    """Built-in CVPipeline stage adapting any ObjectDetector."""

    def __init__(self, detector: ObjectDetector, *, stage_name: str = "detect") -> None:
        self.detector = detector
        self.stage_name = stage_name

    async def process(self, context: CVFrameContext) -> CVFrameContext:
        context.detections = await self.detector.detect(context.frame)
        return context


class TrackingStage(CVPipelineStage):
    """Built-in CVPipeline stage adapting any ObjectTracker."""

    def __init__(self, tracker: ObjectTracker, *, stage_name: str = "track") -> None:
        self.tracker = tracker
        self.stage_name = stage_name

    async def process(self, context: CVFrameContext) -> CVFrameContext:
        if context.detections is None:
            raise CVPipelineError(
                "TrackingStage requires detections from a preceding DetectionStage"
            )
        context.tracks = await self.tracker.update(
            context.detections,
            timestamp_ms=context.frame.timestamp_ms,
        )
        return context


class CVPipeline:
    """Composable asynchronous computer vision pipeline with per-frame timeouts."""

    def __init__(
        self,
        stages: list[CVPipelineStage],
        *,
        frame_timeout_seconds: float = 10.0,
    ) -> None:
        if frame_timeout_seconds <= 0:
            raise ValueError("frame_timeout_seconds must be positive")
        self.stages = list(stages)
        self.frame_timeout_seconds = frame_timeout_seconds

    async def run_frame(self, frame: VideoFrame) -> CVFrameContext:
        context = CVFrameContext(frame=frame)
        for stage in self.stages:
            started = time.perf_counter()
            try:
                context = await asyncio.wait_for(
                    stage.process(context),
                    timeout=self.frame_timeout_seconds,
                )
            except asyncio.TimeoutError as error:
                raise CVPipelineError(
                    f"CV stage '{stage.stage_name}' timed out after "
                    f"{self.frame_timeout_seconds}s"
                ) from error
            except CVPipelineError:
                raise
            except Exception as error:
                raise CVPipelineError(
                    f"CV stage '{stage.stage_name}' failed: {error}"
                ) from error
            context.stage_timings_ms[stage.stage_name] = round(
                (time.perf_counter() - started) * 1000.0,
                2,
            )
        return context
