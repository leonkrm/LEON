# LEON Release Notes

## v1.0.0 — Initial Local-First Platform Baseline (Pending Commit Approval)

**Target Platform:** Fedora 45 GNOME Wayland · Python 3.13.18 · Intel Core i7-12700H · 16 GB RAM · NVIDIA RTX 4050 Laptop (6 GB VRAM) · Ollama `0.40.26` (`qwen3:8b`).

---

### Highlights & Verified Capabilities

#### Core Platform & AI Runtime
- **FastAPI Core Orchestrator (`v1.0.0`, 61 endpoints):** Lifespan resource management, Dependency Injection, strict Pydantic v2 validation, and normalized HTTP error handling (`core/orchestrator/main.py`, `core/config.py`).
- **Conversation Management (`HARDWARE VERIFIED`):** Multi-session dialogs, explicit `404` for unknown session IDs, per-session `asyncio.Lock`, context window guards, and persistent reload (`core/conversation/manager.py`).
- **Persistent Memory (`INTEGRATION TESTED`):** SQLite repository (`WAL` mode) behind an abstract `MemoryRepository` interface with SQL migrations (`001`, `002`), user consent controls, plaintext secret blocking/redaction, and full restart recovery (`modules/memory/`).
- **Hybrid Model Router (`HARDWARE VERIFIED` local / `INTEGRATION TESTED` cloud mock):** Unified `AIProvider` contract, local `OllamaProvider` serialized (`max_concurrent_requests=1`) for 6 GB VRAM safety, OpenAI-compatible cloud provider base (disabled by default), configurable `configs/models.yaml`, and fallback chains (`core/model_router/`).
- **Multilingual Subsystem (`INTEGRATION TESTED`):** Automatic detection, code-switching handling, user/session language locking, and context preservation across **Russian (`ru`)**, **Kazakh (`kk`)**, **English (`en`)**, **Korean (`ko`)**, and **Chinese (`zh`)**, with Uzbek (`uz`) reserved (`core/language/`, `configs/languages.yaml`).

#### Knowledge, Agents, Multimodal & Desktop
- **Knowledge Base & Grounded RAG (`INTEGRATION TESTED`):** `PDF`, `TXT`, and `Markdown` ingestion, chunking, `SQLiteVectorStore`, semantic retrieval, verified source & page citations, duplicate/corrupted file handling, and prompt-injection defense (`modules/knowledge/`).
- **Safe Autonomous Agents (`INTEGRATION TESTED`):** `Research`, `Coding`, `File`, and `System` agents with executable allowlisted tools, `WorkspaceGuard` sandbox, explicit user approval for writes, task cancellation, and emergency Kill Switch (`modules/agent/`).
- **Speech System (`HARDWARE VERIFIED` for `espeak-ng` TTS / `IN PROGRESS` for STT):** Real offline 5-language WAV synthesis via `espeak-ng`, WAV quality validator, multilingual wake word («Леон»), `SpeechMemoryGuard`, PipeWire audio adapters, and `faster-whisper`/`piper` engine adapters (`modules/speech/`).
- **Native Wayland Desktop GUI (`HARDWARE VERIFIED` baseline):** `PySide6-Essentials` (Qt 6.12) client with Obsidian & Amber (Dark) and Alabaster & Slate (Light) themes across 6 screens (`Home`, `Chat`, `Knowledge`, `Agents`, `Memory`, `Settings`), decoupled from Core over HTTP with zero backend imports (`apps/desktop/`).
- **Vision & Integrations (`INTEGRATION TESTED`):** `PNG`/`JPEG`/`WEBP` validation (anti-decompression-bomb & corruption checks), 0-VRAM local visual features, `OllamaVisionProvider`, untrusted visual chat context, `default-deny` camera/CV pipeline contracts, and unified `Integration` manager for `api`, `external_service`, `local_app`, and `device` (`modules/vision/`, `modules/integrations/`).

#### Security & Reliability Hardening (Stage 10 + Phase 1)
- **Loopback-by-default & Mandatory LAN Auth:** `core/config.py` blocks non-loopback binding unless `LEON_ALLOW_LAN=true` and `LEON_API_TOKEN` (>= 16 chars) are set; `APIAccessControlMiddleware` enforces `hmac.compare_digest` Bearer / `X-LEON-API-Key` validation and security headers.
- **Minimal Unauthenticated `/health` (SEC-05):** When `LEON_API_TOKEN` is active, unauthenticated `GET /health` exposes only minimal liveness (`{"leon_core": "running", "status": "ok"}`); authenticated callers (including Desktop `LeonAPIClient` via `LEON_API_TOKEN` — SEC-04) receive full diagnostics.
- **Private Data Permissions (SEC-01, SEC-02, SEC-03):** Enforced `0700` on private directories and `0600` on SQLite DB/`-wal`/`-shm` files, `.env` (with read-free startup permission warning), Desktop settings JSON, and pre-restore quarantined DB files.
- **Defense in Depth:** `RequestSizeLimitMiddleware` (16 MB default), symlink-safe `SafeLocalFileGuard`, global `SecretRedactingFilter` on logs, and online SQLite `DatabaseBackupManager` with SHA-256 verification and atomic corruption recovery (`core/security/`, `core/reliability/`).

#### Independent Research Track (`model-lab/`)
- **Component 1 — Tokenizer (`UNIT TESTED`):** Isolated `lab_utils` RAM/VRAM/time telemetry, `CharTokenizer`, lossless UTF-8 `ByteBPETokenizer` (`0%` OOV across 5 languages + code), reproducible Experiment 01 artifacts, and 7-section report (`model-lab/`).

---

### Verification Summary

- **Python compilation (`py_compile`):** `154 / 154` files passed
- **Dependency consistency (`.venv/bin/pip check`):** `No broken requirements found.`
- **Main LEON automated suite:** `179 passed, 1 skipped` (0 failures)
- **Live Ollama + Qwen 3 8B check (`LEON_RUN_INTEGRATION=1`):** `1 passed`
- **Model Lab suite:** `7 passed`
- **Total verified:** `187 passed, 0 failed`
- **Secret & Git hygiene scan:** `0` secrets or ignored sensitive files in commit candidates.

---

### Known Limitations & Next Planned Phases

1. **Desktop UI threading (Phase 3):** HTTP requests currently run synchronously on the Qt main thread (can pause UI during long local model inference) and Desktop does not yet have dedicated screens for Vision, Integrations, Backups, or Kill Switch (Phase 13).
2. **Orchestrator modularity (Phase 4):** `core/orchestrator/main.py` is currently 2 692 lines in a single file and is scheduled for decomposition into `APIRouter` modules without changing API contracts.
3. **Streaming responses (Phase 6):** `ModelRouter.stream()` is implemented, but SSE streaming endpoints and Desktop incremental rendering are scheduled for Phase 6.
4. **Optional local ML runtimes (Phases 8, 10–12):** `faster-whisper` (STT), `piper` (neural TTS), `qwen2.5vl` (VLM), and neural CPU embeddings (`bge-m3` / `multilingual-e5`) are not pre-installed in this baseline; their adapters are unit/integration tested with mocks or CPU fallback (`espeak-ng`, feature-hashing embeddings).
5. **Future platform expansion:** `apps/web/` (Phase 15), `apps/mobile/` (Phase 16), Model Lab Components 2–10 (Phase 17), and CI/CD + `pip-audit` (Phase 19) are planned for subsequent phases.
