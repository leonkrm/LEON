# LEON — Master Development Roadmap (Anchored to Phase 0 Audit)

**Last Updated:** 2027-01-01  
**Hardware Baseline:** Fedora 45 GNOME Wayland · Intel Core i7-12700H · 16 GB RAM · NVIDIA RTX 4050 Laptop (6 GB VRAM) · Ollama + `qwen3:8b`.

This roadmap aligns the 20 phases (Phases 0–19) of the Master Development Plan with the **actual audited state** of `~/LEON` so already-working subsystems are stabilized and improved rather than rewritten from scratch.

---

## Stage I — Stabilization & Reliability

| Phase | Name | Current Status | Focus / Remaining Work |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Complete Repository Audit | **COMPLETED** | Read-only audit + `docs/audits/*` and `docs/roadmap/DEVELOPMENT_ROADMAP.md`. |
| **Phase 1** | Security & Data Protection | **COMPLETED** | SEC-01..SEC-05 implemented and verified (`0700`/`0600` on SQLite Memory/Knowledge + WAL/SHM, `.env` permission warning + `0600`, Desktop settings `0600` + API token auth & redaction, backup quarantine `0600`, minimal unauthenticated `/health`); `187/187` tests pass. Report: `docs/audits/PHASE_1_SECURITY_IMPLEMENTATION.md`. |
| **Phase 2** | Git & Release Management | **COMPLETED** | Audited Git history, hardened `.gitignore`, updated `README.md`, created `docs/development/GIT_WORKFLOW.md` & `docs/releases/RELEASE_NOTES.md`, and created commits `b3601a7` (`v1.0.0`) + `6059adb` (`model-lab/`, published to `origin`). |
| **Phase 3** | Desktop Application Stabilization | **COMPLETED** | Resolved TD-02: added `apps/desktop/workers.py` (`QThreadPool`/`QRunnable` + `CancellationToken` + `key` superseding), abortable `LeonAPIClient`, global `busy_bar`, inline cancel controls, left-rail `Reconnect` button, safe `closeEvent` shutdown, `scripts/run_desktop.py` path fix, and 12 new async/launcher tests (committed as `f8c16d4` and pushed to `origin` with `v1.0.0`). Report: `docs/audits/PHASE_3_DESKTOP_STABILIZATION.md`. |
| **Phase 4** | Core Architecture Refactoring | **COMPLETED** | Resolved TD-01, TD-06, TD-07, TD-08: decomposed `core/orchestrator/main.py` (2 692 -> 136 LOC) into `lifespan.py`, `dependencies.py`, `chat_service.py`, `serializers.py`, `schemas/`, and 10 `routers/` preserving all 57 API endpoints (+ 4 built-in FastAPI docs routes = 61 total) & DI identity; consolidated RAM/VRAM probing in `core/hardware.py` and shared prompt-guard/secret-redaction parity (`214` verified passing offline tests). Report: `docs/audits/PHASE_4_CORE_REFACTORING.md`. |

## Stage II — Core AI Capabilities

| Phase | Name | Current Status | Focus / Remaining Work |
| :--- | :--- | :--- | :--- |
| **Phase 5** | Model Router & AI Runtime | **COMPLETED** | Upgraded `core/model_router/` with granular `httpx.Timeout` & `httpx.Limits` connection pooling, bounded `RetryPolicy` exponential backoff + `Retry-After` handling, Ollama `/api/ps` inspection & automatic `keep_alive: 0` VRAM unloading on model switch and before Vision VLM workloads, `ResourceAwareSelector` using `core/hardware.py`, declarative `model_profiles` in `configs/models.yaml`, and `/api/v1/models/runtime` + `/api/v1/models/unload` endpoints (`223` verified tests incl. live Ollama `qwen3:8b`). Report: `docs/audits/PHASE_5_MODEL_ROUTER_RUNTIME.md`. |
| **Phase 6** | Streaming Conversations | **NEXT** (`stream()` in router only) | Add `POST /api/v1/chat/stream` (SSE), cancellation/disconnect handling, Desktop streaming token rendering, and streaming tests while keeping `/api/v1/chat` backward-compatible. |
| **Phase 7** | Persistent Memory | **INTEGRATION TESTED** | Enhance existing SQLite Memory with FTS5/relevance ranking, conflicting/duplicate memory handling, explicit memory lifecycle (5 categories), and multilingual retrieval benchmarks. |
| **Phase 8** | Knowledge System & RAG | **INTEGRATION TESTED** | Add DOCX & HTML loaders, benchmark CPU multilingual neural embeddings (`multilingual-e5-small` vs `bge-m3` vs current hashing), add hybrid lexical+semantic retrieval and retrieval quality evaluation. |
| **Phase 9** | Autonomous Agent System | **INTEGRATION TESTED** | Persist task states, approvals, and execution audit logs in SQLite; add optional LLM-assisted task planner with strict `ToolRegistry` validation and result verification while keeping all safety gates. |

## Stage III — Multimodal LEON

| Phase | Name | Current Status | Focus / Remaining Work |
| :--- | :--- | :--- | :--- |
| **Phase 10** | Speech Recognition (STT) | **IN PROGRESS** (adapter mocked) | Install and benchmark `faster-whisper` (`small`, CPU `int8`), test real physical PipeWire microphone capture across `ru/kk/en/ko/zh`, measure latency & RAM/VRAM. |
| **Phase 11** | Text-to-Speech (TTS) | **HARDWARE VERIFIED** (`espeak-ng`) / **IN PROGRESS** (neural) | Evaluate `piper` neural voices alongside `espeak-ng`, add voice selection/speed controls, test real pronunciation across all 5 languages honestly. |
| **Phase 12** | Vision & Multimodal Interaction | **INTEGRATION TESTED** (local) / **MOCKED** (VLM) | Evaluate compact VLM within 6 GB VRAM (with `qwen3:8b` unload coordination), live visual Q&A & screenshot analysis tests, keep `LEON-STORE-AI` strictly separate. |
| **Phase 13** | Desktop Experience | **HARDWARE VERIFIED** (Stage 8 UI) | Add streaming chat UI, Vision panel, Integrations panel, System Integrity/Backup panel, Agent Kill Switch control, and polish GNOME Wayland UX. |

## Stage IV — Platform Expansion & Research

| Phase | Name | Current Status | Focus / Remaining Work |
| :--- | :--- | :--- | :--- |
| **Phase 14** | Integrations | **INTEGRATION TESTED** | Add declarative `configs/integrations.yaml`, permission/approval UX, and concrete safe local/API connectors. |
| **Phase 15** | Web Application | **NOT STARTED** (`apps/web/.gitkeep`) | Thin browser client over LEON Core REST/SSE API with mandatory auth & HTTP rate limiting. |
| **Phase 16** | Mobile Application | **NOT STARTED** (`apps/mobile/.gitkeep`) | Android/iOS client over stabilized authenticated backend API. |
| **Phase 17** | Model Lab | **IN PROGRESS** (1 / 10 completed) | Complete remaining 9 components sequentially (Preprocessing -> Embeddings -> Attention -> Transformer -> Training -> Datasets -> Pretraining -> Fine-tuning -> Evaluation), each with tests and 7-section report. |
| **Phase 18** | Database & Scalability | **NOT STARTED** | Evaluate PostgreSQL/`pgvector` and optional SQLite at-rest encryption only when concrete scaling/security needs justify migration. |
| **Phase 19** | CI/CD & Quality Assurance | **NOT STARTED** | Add GitHub Actions (`pytest`, `ruff`, `mypy`, `pip-audit`) without private credentials or user data. |

---

## Recommended Execution Order Adjustments

The proposed order **Phases 0 -> 19** is sound with **one minor sequencing recommendation**:
- **Move basic CI/linting (`ruff` + `pip-audit` locally) or keep Phase 1 -> 2 -> 3 -> 4 intact:** Strictly keeping **Phase 1 (Security & Data Protection)** before **Phase 2 (Git & Release Management)** is ideal because fixing `.env`/`data/` permissions and database permission enforcement before the first clean release commit ensures the v1.0.0 baseline starts secure.
- **Keep Phase 3 (Desktop Async Workers) right before Phase 6 (Streaming)**, and **Phase 4 (Core Refactoring) before Phases 5–9**, so new streaming/memory/RAG/agent endpoints are added to clean modular `APIRouter` files rather than inflating a 2 656-line `main.py`.
