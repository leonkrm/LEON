import ast
import asyncio
import io
import json
from pathlib import Path

import httpx
from PIL import Image
import pytest

from modules.vision import (
    BoundingBox,
    CVPipeline,
    CVPipelineError,
    CVPipelineStage,
    CameraPermissionError,
    CameraPermissionPolicy,
    CameraStreamConfig,
    CameraStreamSource,
    CorruptedImageError,
    DetectedObject,
    DetectionResult,
    DetectionStage,
    ImageFormat,
    ImageLoader,
    ImageResourceLimits,
    ImageTooLargeError,
    LocalImageFeatureExtractor,
    ObjectDetector,
    ObjectTracker,
    OllamaVisionProvider,
    TrackFrameResult,
    TrackedObject,
    TrackingStage,
    UnsupportedImageFormatError,
    VideoFrame,
    VisionModelError,
    VisionModelUnavailableError,
    VisionResourceGuard,
    VisionResourceLimitError,
    VisionResourceSnapshot,
    VisionService,
    VisionTimeoutError,
)


def make_image_bytes(
    fmt: str = "PNG",
    *,
    size: tuple[int, int] = (120, 80),
    color: tuple[int, int, int] = (200, 120, 40),
    mode: str = "RGB",
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_image_loader_valid_png_jpeg_webp_and_feature_extraction(
    tmp_path: Path,
) -> None:
    loader = ImageLoader()
    extractor = LocalImageFeatureExtractor()

    for ext, pil_fmt, expected in (
        (".png", "PNG", ImageFormat.PNG),
        (".jpg", "JPEG", ImageFormat.JPEG),
        (".webp", "WEBP", ImageFormat.WEBP),
    ):
        path = tmp_path / f"sample{ext}"
        path.write_bytes(make_image_bytes(pil_fmt, size=(160, 100), color=(40, 120, 220)))
        loaded = loader.load_file(path)

        assert loaded.metadata.format == expected
        assert loaded.metadata.width == 160
        assert loaded.metadata.height == 100
        assert loaded.metadata.orientation == "landscape"
        assert loaded.metadata.size_bytes > 0
        assert len(loaded.metadata.sha256) == 64

        features = extractor.extract(loaded)
        assert len(features.dominant_colors) >= 1
        assert 0.0 <= features.brightness <= 1.0
        assert 0.0 <= features.contrast <= 1.0
        assert "landscape" in features.tags
        assert expected.value in features.tags


def test_image_loader_rejects_corrupted_truncated_and_empty_images(
    tmp_path: Path,
) -> None:
    loader = ImageLoader()

    # Empty bytes / empty file
    with pytest.raises(CorruptedImageError, match="empty"):
        loader.load_bytes(b"", filename="empty.png")

    empty_file = tmp_path / "zero.png"
    empty_file.write_bytes(b"")
    with pytest.raises(CorruptedImageError, match="empty"):
        loader.load_file(empty_file)

    # Random garbage with valid extension
    with pytest.raises(CorruptedImageError):
        loader.load_bytes(b"not-a-valid-image-payload", filename="broken.png")

    # Truncated PNG (valid magic header, truncated body)
    valid_png = make_image_bytes("PNG", size=(64, 64))
    truncated_png = valid_png[: len(valid_png) // 2]
    with pytest.raises(CorruptedImageError):
        loader.load_bytes(truncated_png, filename="trunc.png")

    # Truncated JPEG
    valid_jpg = make_image_bytes("JPEG", size=(128, 128))
    truncated_jpg = valid_jpg[: len(valid_jpg) // 3]
    with pytest.raises(CorruptedImageError):
        loader.load_bytes(truncated_jpg, filename="trunc.jpg")


def test_image_loader_rejects_unsupported_formats() -> None:
    loader = ImageLoader()

    # Unsupported extension
    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(make_image_bytes("PNG"), filename="photo.bmp")

    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(b"<svg><rect/></svg>", filename="vector.svg")

    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(b"plain text", filename="notes.txt")

    # Unsupported magic bytes without filename (BMP, GIF, SVG)
    bmp_bytes = make_image_bytes("BMP", size=(32, 32))
    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(bmp_bytes)

    gif_bytes = make_image_bytes("GIF", size=(32, 32))
    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(gif_bytes)

    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")


def test_image_loader_enforces_byte_size_and_pixel_dimension_limits() -> None:
    strict_limits = ImageResourceLimits(
        max_file_size_bytes=2048,
        max_width=128,
        max_height=128,
        max_pixels=10_000,
    )
    loader = ImageLoader(strict_limits)

    # Exceeds byte size limit
    with pytest.raises(ImageTooLargeError, match="bytes"):
        loader.load_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 3000, filename="huge.png")

    # Exceeds pixel / width-height limit (solid color compresses tiny in bytes!)
    wide_png = make_image_bytes("PNG", size=(200, 60), color=(0, 0, 0))
    assert len(wide_png) < 2048
    with pytest.raises(ImageTooLargeError, match="exceed"):
        loader.load_bytes(wide_png, filename="wide.png")

    # Exceeds max_pixels (110x110 = 12,100 > 10,000) while width/height <= 128
    bomb_png = make_image_bytes("PNG", size=(110, 110), color=(10, 10, 10))
    assert len(bomb_png) < 2048
    with pytest.raises(ImageTooLargeError, match="pixel"):
        loader.load_bytes(bomb_png, filename="pixels.png")


@pytest.mark.asyncio
async def test_ollama_vision_provider_success_and_error_handling() -> None:
    mode = {"behavior": "json_ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5vl:7b"}]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            assert body["messages"][0]["images"]  # base64 image attached
            if mode["behavior"] == "json_ok":
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen2.5vl:7b",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "summary": "A minimalist workstation with a laptop.",
                                    "details": ["Warm amber lighting", "Clean wooden desk"],
                                    "objects": ["laptop", "desk", "monitor"],
                                    "text_in_image": "LEON v1",
                                    "scene_type": "indoor_office",
                                }
                            ),
                        },
                    },
                )
            if mode["behavior"] == "timeout":
                raise httpx.ReadTimeout("vision timeout")
            if mode["behavior"] == "connect_error":
                raise httpx.ConnectError("connection refused")
            if mode["behavior"] == "model_404":
                return httpx.Response(404, json={"error": "model not found"})
            if mode["behavior"] == "bad_json":
                return httpx.Response(200, text="<html>broken</html>")
            if mode["behavior"] == "empty_content":
                return httpx.Response(
                    200,
                    json={"model": "qwen2.5vl:7b", "message": {"content": "   "}},
                )
        return httpx.Response(404)

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    provider = OllamaVisionProvider(client=client, default_model="qwen2.5vl:7b")
    guard = VisionResourceGuard(
        snapshot_provider=lambda: VisionResourceSnapshot(
            available_ram_mb=6000,
            free_vram_mb=5000,
        )
    )
    service = VisionService(provider=provider, resource_guard=guard)

    assert await provider.health() is True
    assert await provider.model_available() is True

    png_bytes = make_image_bytes("PNG", size=(100, 80))
    result = await service.analyze_image_bytes(
        png_bytes,
        filename="desk.png",
        language="en",
    )
    assert "minimalist workstation" in result.description.summary
    assert "laptop" in result.description.objects_mentioned
    assert result.description.text_in_image == "LEON v1"
    assert result.features.model_features.get("scene_type") == "indoor_office"
    assert "[UNTRUSTED VISUAL INPUT" in result.conversation_context
    assert "[END VISUAL INPUT]" in result.conversation_context
    assert len(result.warnings) == 1

    # Timeout error
    mode["behavior"] = "timeout"
    with pytest.raises(VisionTimeoutError):
        await service.analyze_image_bytes(png_bytes, filename="desk.png")

    # Connection error
    mode["behavior"] = "connect_error"
    with pytest.raises(VisionModelUnavailableError):
        await service.analyze_image_bytes(png_bytes, filename="desk.png")

    # Model 404
    mode["behavior"] = "model_404"
    with pytest.raises(VisionModelUnavailableError):
        await service.analyze_image_bytes(png_bytes, filename="desk.png")

    # Malformed JSON response
    mode["behavior"] = "bad_json"
    with pytest.raises(VisionModelError, match="malformed JSON"):
        await service.analyze_image_bytes(png_bytes, filename="desk.png")

    # Empty description
    mode["behavior"] = "empty_content"
    with pytest.raises(VisionModelError, match="empty"):
        await service.analyze_image_bytes(png_bytes, filename="desk.png")


@pytest.mark.asyncio
async def test_vision_resource_guard_blocks_low_ram_and_low_vram() -> None:
    low_ram_guard = VisionResourceGuard(
        limits=ImageResourceLimits(min_free_ram_mb=2048),
        snapshot_provider=lambda: VisionResourceSnapshot(
            available_ram_mb=512,
            free_vram_mb=4000,
        ),
    )
    with pytest.raises(VisionResourceLimitError, match="RAM"):
        low_ram_guard.check_inference_budget(estimated_ram_mb=1024)

    low_vram_guard = VisionResourceGuard(
        limits=ImageResourceLimits(min_free_vram_mb=2000),
        snapshot_provider=lambda: VisionResourceSnapshot(
            available_ram_mb=8000,
            free_vram_mb=800,
        ),
    )
    with pytest.raises(VisionResourceLimitError, match="VRAM"):
        low_vram_guard.check_inference_budget(
            estimated_ram_mb=512,
            estimated_vram_mb=3000,
            require_gpu=True,
        )


@pytest.mark.asyncio
async def test_camera_permission_policy_default_deny_and_cv_pipeline() -> None:
    class DummyCameraStream(CameraStreamSource):
        async def _connect_stream(self) -> None:
            return None

        async def _read_stream_frame(self) -> VideoFrame | None:
            return VideoFrame(
                frame_index=0,
                timestamp_ms=0.0,
                width=640,
                height=480,
                format="jpeg",
                raw_bytes=b"frame",
                source_id=self.config.stream_id,
            )

        async def _disconnect_stream(self) -> None:
            return None

    cfg = CameraStreamConfig(
        stream_id="cam-lobby-1",
        uri="rtsp://192.168.1.50/stream1",
    )

    # 1. Default policy strictly denies connecting to any camera
    default_cam = DummyCameraStream(cfg)
    with pytest.raises(CameraPermissionError, match="disabled"):
        await default_cam.open()
    assert default_cam.is_connected is False

    # 2. Enabled policy without allowlist entry still denies
    unlisted_cam = DummyCameraStream(
        cfg,
        policy=CameraPermissionPolicy(
            allow_camera_streams=True,
            allowed_stream_ids=frozenset({"other-cam"}),
        ),
    )
    with pytest.raises(CameraPermissionError, match="allowlist"):
        await unlisted_cam.open()

    # 3. Explicitly authorized & allowlisted stream opens cleanly
    allowed_cam = DummyCameraStream(
        cfg,
        policy=CameraPermissionPolicy(
            allow_camera_streams=True,
            allowed_stream_ids=frozenset({"cam-lobby-1"}),
        ),
    )
    await allowed_cam.open()
    assert allowed_cam.is_connected is True
    frame = await allowed_cam.read_frame()
    assert frame is not None and frame.source_id == "cam-lobby-1"
    await allowed_cam.close()
    assert allowed_cam.is_connected is False

    # 4. Composable CVPipeline: DetectionStage -> TrackingStage
    class MockDetector(ObjectDetector):
        async def detect(self, target) -> DetectionResult:
            return DetectionResult(
                objects=(
                    DetectedObject(
                        label="person",
                        confidence=0.92,
                        bbox=BoundingBox(0.1, 0.2, 0.4, 0.8),
                    ),
                ),
                model="mock-det",
                frame_index=0,
            )

    class MockTracker(ObjectTracker):
        async def update(
            self,
            detections: DetectionResult,
            *,
            timestamp_ms: float,
        ) -> TrackFrameResult:
            tracks = tuple(
                TrackedObject(
                    track_id=f"trk-{idx}",
                    label=obj.label,
                    confidence=obj.confidence,
                    bbox=obj.bbox,
                )
                for idx, obj in enumerate(detections.objects, start=1)
            )
            return TrackFrameResult(
                frame_index=detections.frame_index or 0,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
            )

        def reset(self) -> None:
            return None

    pipeline = CVPipeline(
        [DetectionStage(MockDetector()), TrackingStage(MockTracker())]
    )
    ctx = await pipeline.run_frame(frame)
    assert ctx.detections is not None and len(ctx.detections.objects) == 1
    assert ctx.tracks is not None and ctx.tracks.tracks[0].track_id == "trk-1"
    assert "detect" in ctx.stage_timings_ms and "track" in ctx.stage_timings_ms

    # 5. Stage timeout raises CVPipelineError
    class SlowStage(CVPipelineStage):
        stage_name = "slow"

        async def process(self, context):
            await asyncio.sleep(0.5)
            return context

    slow_pipeline = CVPipeline([SlowStage()], frame_timeout_seconds=0.05)
    with pytest.raises(CVPipelineError, match="timed out"):
        await slow_pipeline.run_frame(frame)


def test_vision_and_integrations_architectural_independence() -> None:
    """Verify modules/vision and modules/integrations are decoupled from Core and LEON-STORE-AI."""
    root = Path(__file__).resolve().parents[2]
    forbidden_roots = {"core", "apps"}
    forbidden_modules = {"memory", "knowledge", "agent", "speech"}

    for pkg in ("vision", "integrations"):
        pkg_dir = root / "modules" / pkg
        py_files = sorted(pkg_dir.rglob("*.py"))
        assert len(py_files) >= 5
        for path in py_files:
            content = path.read_text(encoding="utf-8")
            assert "LEON-STORE-AI" not in content
            assert "leon_store_ai" not in content.lower()
            tree = ast.parse(content, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    assert parts[0] not in forbidden_roots, (
                        f"{path.name} must not import {node.module}"
                    )
                    if len(parts) >= 2 and parts[0] == "modules":
                        assert parts[1] not in forbidden_modules, (
                            f"{path.name} must not import {node.module}"
                        )
