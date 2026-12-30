# ADR 0006: Vision Module & Extensible Integrations Architecture

- **Status:** Accepted
- **Stage:** Stage 9 — Vision & Integrations
- **Hardware Target:** Fedora 45 GNOME Wayland, Intel i7-12700H, 16 GB RAM, RTX 4050 Laptop (6 GB VRAM)

## Context

LEON needs an independent Vision subsystem capable of validating and analyzing images, extracting visual features, describing images via a suitable vision model, and injecting visual context into conversations — while preparing clean contracts for future video, IP camera streams, object detection, object tracking, and CV pipelines.

At the same time, LEON needs a unified Integrations subsystem for APIs, external services, local apps, and devices with strict per-integration permissions, settings, resource limits, and error isolation.

**Hard boundary:** `LEON-STORE-AI` is a separate retail video-analytics project and MUST NOT be mixed into LEON Core or copied automatically.

## Decisions

### 1. Image Processing Dependency: `Pillow`
- Selected **`Pillow>=11.0,<13.0`** (~6.9 MB wheel, zero GPU/VRAM usage, native Python 3.13 wheel).
- Provides reliable multi-format binary verification (`PNG`, `JPEG`, `WEBP`), mid-stream corruption detection (`verify()` + full `load()`), decompression-bomb defense (`MAX_IMAGE_PIXELS` + pre-decode size checks), and zero-VRAM local visual feature extraction (dominant colors, luminance, contrast, aspect ratio, orientation).
- Rejected heavy CV stacks (`opencv-python`, `torch`, `ultralytics`) in Stage 9 Core dependencies to keep memory footprint lean alongside Qwen3 8B on 6 GB VRAM.

### 2. Vision Model Integration
- Defined an abstract `VisionModelProvider` contract plus `OllamaVisionProvider`, targeting Ollama's native multimodal `/api/chat` (`images: [base64]`) interface for local vision-language models (e.g., `qwen2.5vl:7b`, `llama3.2-vision`, `llava`) without coupling Vision to Conversation or FastAPI.
- Enforced `VisionResourceGuard` (RAM/VRAM checks) before invoking vision models so heavy models cannot silently exhaust the 6 GB VRAM / 16 GB RAM envelope.
- Visual context passed to conversations is explicitly delimited as untrusted visual input so text inside images cannot act as system instructions.

### 3. Future CV & Camera Architecture
- Defined standalone, reusable contracts (`VideoSource`, `CameraStreamSource`, `CameraPermissionPolicy`, `ObjectDetector`, `ObjectTracker`, `CVPipelineStage`, `CVPipeline`) under `modules/vision/pipeline.py`.
- `CameraPermissionPolicy` enforces **default-deny**: no camera stream can connect unless explicitly authorized (`allow_camera_streams=True`) and allowlisted.
- These contracts are project-agnostic and can be reused in future computer vision systems without importing or coupling `LEON-STORE-AI`.

### 4. Unified Integrations Subsystem (`modules/integrations/`)
- Unified `Integration` interface with four explicit categories: `api`, `external_service`, `local_app`, `device`.
- Every integration carries typed `IntegrationSettings`, `IntegrationPermissions` (default-deny for write/network/local_exec/device_access), `IntegrationResourceLimits` (timeout, max response bytes, per-minute rate limit, concurrency cap), and normalized error hierarchy.
- Secrets are referenced strictly by environment variable name (`secret_env_var`) and never stored in plaintext config or returned in API responses.
