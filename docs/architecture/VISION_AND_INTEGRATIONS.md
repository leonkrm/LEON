# LEON Vision & Integrations Architecture (Stage 9)

## 1. Vision Module (`modules/vision/`)

`modules/vision/` is completely independent from `core/conversation/`, `modules/memory/`, `modules/knowledge/`, `modules/agent/`, and `LEON-STORE-AI`.

### Components

1. **Image Loader & Validator** (`modules/vision/loader.py`)
   - Supports `PNG`, `JPEG`, `WEBP` via magic-byte inspection + extension consistency check.
   - Enforces maximum file bytes (`max_file_size_bytes`) and maximum pixel dimensions (`max_width`, `max_height`, `max_pixels`) before decoding to prevent decompression bombs.
   - Detects truncated or corrupted image payloads via full decode verification.
2. **Visual Feature Extractor** (`modules/vision/features.py`)
   - `VisualFeatureExtractor` interface and zero-VRAM `LocalImageFeatureExtractor` extracting mean RGB, perceptual brightness, contrast, dominant hex palette, aspect ratio, orientation, alpha presence, and structural tags.
3. **Vision Model Providers** (`modules/vision/providers.py`)
   - `VisionModelProvider` interface and `OllamaVisionProvider` for multimodal description and semantic feature extraction via Ollama's `/api/chat` `images` field.
   - Strict timeout, availability, and response schema validation.
4. **Resource Guard** (`modules/vision/resource_guard.py`)
   - `VisionResourceGuard` checks free system RAM and GPU VRAM before running model inference.
5. **Vision Service & Conversation Bridge** (`modules/vision/service.py`)
   - Coordinates validation, local feature extraction, resource checks, and model description.
   - Formats visual analysis into an untrusted-input-delimited conversation context block (`[UNTRUSTED VISUAL INPUT] ... [END VISUAL INPUT]`).
6. **Future Computer Vision Contracts** (`modules/vision/pipeline.py`)
   - Reusable abstractions for `VideoSource`, `CameraStreamSource`, `CameraPermissionPolicy` (default-deny), `ObjectDetector`, `ObjectTracker`, `CVPipelineStage`, and `CVPipeline`.
   - Cameras cannot connect without explicit authorization and stream allowlisting.

## 2. Integrations Module (`modules/integrations/`)

`modules/integrations/` provides a unified, permission-governed framework for external and local extensions.

### Categories (`IntegrationKind`)
- **`api`** (`HTTPAPIIntegration`) — HTTP/REST endpoints with host allowlisting, timeout, response byte limit, and JSON schema validation.
- **`external_service`** (`ExternalServiceIntegration`) — SaaS/external services with env-only secret resolution (`secret_env_var`).
- **`local_app`** (`LocalAppIntegration`) — local desktop/CLI applications restricted to explicitly whitelisted actions (no arbitrary shell execution).
- **`device`** (`DeviceIntegration`) — local/hardware devices gated by `allow_device_access` and explicit approval (default-deny).

### Centralized Enforcement (`IntegrationManager`)
Every execution passes through:
1. Registry lookup & enabled check (`IntegrationNotFoundError` / `IntegrationUnavailableError`).
2. Settings validation (`IntegrationConfigError`).
3. Per-integration permissions check (`IntegrationPermissionError`).
4. Rate limit & concurrency guard (`IntegrationResourceError`).
5. Strict async timeout (`IntegrationTimeoutError`).
6. Response validation (`IntegrationResponseError`).

## 3. Core Separation Boundary

- `core/orchestrator/main.py` exposes thin HTTP endpoints (`/api/v1/vision/*`, `/api/v1/integrations/*`) delegating strictly to `VisionService` and `IntegrationManager`.
- `LEON-STORE-AI` remains a completely separate project; none of its code or cameras are coupled to LEON Core.
