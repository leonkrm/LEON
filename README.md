# LEON — Personal AI Companion & Autonomous Agent Platform (v1.0.0)

LEON is a modular, local-first hybrid AI companion and autonomous agent platform built for **Fedora 45 GNOME Wayland** and **Python 3.13**, running **Qwen3 8B** locally through **Ollama**.

## Release 1.0 Capabilities

- **Conversation Core & Persistent Memory** — Multi-session conversations with SQLite persistence, schema migrations, user-controlled long-term memory, consent settings, and plaintext secret rejection (`core/conversation/`, `modules/memory/`).
- **Hybrid Model Router** — Provider-agnostic AI routing (`OllamaProvider` local default + cloud-ready OpenAI-compatible adapters, timeouts, fallback chain, and single-model 6 GB VRAM concurrency protection) (`core/model_router/`).
- **Multilingual Language System** — Automatic detection, explicit user/session language locking, code-switching support, and context preservation across **Russian (`ru`)**, **Kazakh (`kk`)**, **English (`en`)**, **Korean (`ko`)**, and **Chinese (`zh`)**, with Uzbek (`uz`) prepared architecturally (`core/language/`).
- **Knowledge Base & RAG** — Local ingestion of `PDF`, `TXT`, and `Markdown` documents, chunking, vector storage, semantic search, grounded Q&A with verified page citations, and prompt-injection defense (`modules/knowledge/`).
- **Autonomous Agents & Tools** — Safe, allowlisted **Research**, **Coding**, **File**, and **System** agents with sandboxed workspace access, explicit user confirmation for writes, task cancellation, and an emergency **Kill Switch** (`modules/agent/`).
- **Speech System** — PipeWire microphone/playback integration, real local multilingual TTS (`espeak-ng` + optional `piper`), STT adapter (`faster-whisper`), wake-word detection («Леон» / `Leon` / `레온` / `莱昂`), and voice session lifecycle (`modules/speech/`).
- **Desktop Application** — Native Wayland Qt 6 (`PySide6-Essentials`) GUI with Dark/Light LEON themes, Home Command Center, Chat, Knowledge Base & Sources, Agents & Approvals, Memory Control, Voice controls, and System Settings — zero AI logic duplicated in the GUI (`apps/desktop/`).
- **Vision & Integrations** — Independent `PNG`/`JPEG`/`WEBP` image validation, zero-VRAM feature extraction, multimodal `OllamaVisionProvider`, reusable CV/Video/Camera contracts (cameras default-deny), and a unified permission-gated Integrations framework (`api`, `external_service`, `local_app`, `device`) (`modules/vision/`, `modules/integrations/`).
- **Security & Reliability** — Loopback-only default API with mandatory strong Bearer token for LAN mode, HTTP request size limiting, `SafeLocalFileGuard` (symlink-safe), global log secret redaction, online SQLite backups with SHA-256 verification, and atomic corruption recovery (`core/security/`, `core/reliability/`).

## Quick Start (Fedora 45)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-desktop.txt -r requirements-dev.txt
cp .env.example .env
chmod 600 .env
```

Ensure Ollama is running with `qwen3:8b`:

```bash
ollama list
# If missing: ollama pull qwen3:8b
```

Run **LEON Core API** (Terminal 1):

```bash
.venv/bin/uvicorn core.orchestrator.main:app --host 127.0.0.1 --port 8000
```

Run **LEON Desktop** (Terminal 2):

```bash
.venv/bin/python -m apps.desktop.main
```

Run automated verification:

```bash
# Full offline unit, integration, desktop, security, reliability, and E2E test suite
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v

# Model Lab isolated test suite
.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v

# Optional live Ollama + Qwen 3 8B check
LEON_RUN_INTEGRATION=1 QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v tests/integration/test_ollama_integration.py
```

## Documentation

- [Installation & Launch Guide (Fedora 45)](docs/INSTALL_AND_RUN.md)
- [REST API Reference](docs/API.md)
- [Backup, Recovery & Incident Runbook](docs/RECOVERY.md)
- [Release Notes (v1.0.0)](docs/releases/RELEASE_NOTES.md)
- [Git & Release Workflow](docs/development/GIT_WORKFLOW.md)
- [Master Development Roadmap](docs/roadmap/DEVELOPMENT_ROADMAP.md)
- [System Architecture](docs/architecture/SYSTEM_ARCHITECTURE.md)
- [LLM & Model Strategy](docs/architecture/LEON_LLM.md)
- [Persistent Memory Architecture](docs/architecture/MEMORY.md)
- [Agent & Tools Architecture](docs/architecture/AGENT.md)
- [Vision & Integrations Architecture](docs/architecture/VISION_AND_INTEGRATIONS.md)
- [Architecture Decision Records (ADRs)](docs/decisions/README.md)
- [Phase 0 Audit & Technical Debt](docs/audits/PROJECT_AUDIT.md)
- [Phase 1 Security Implementation Report](docs/audits/PHASE_1_SECURITY_IMPLEMENTATION.md)
- [Security & Reliability Audit](docs/SECURITY_AND_RELIABILITY_AUDIT.md)
- [Model Lab Research Track](model-lab/README.md)

## Scope & Boundaries

- **Release 1.0** delivers Core API, Persistent Memory, Hybrid Model Router (`Ollama + qwen3:8b`), Multilingual (`ru/kk/en/ko/zh`), Knowledge/RAG (`PDF`/`TXT`/`MD`), Safe Autonomous Agents, Speech (`espeak-ng` TTS + `faster-whisper`/`piper` adapters), Native Wayland Desktop GUI, Vision (`PNG`/`JPEG`/`WEBP` + `OllamaVisionProvider` + CV contracts), Integrations, and Security/Reliability hardening.
- Optional heavy local runtimes (`faster-whisper` STT, `piper` neural TTS, `qwen2.5vl` VLM, neural CPU embeddings) are not pre-installed in `.venv`/Ollama and can be enabled incrementally within the 16 GB RAM / 6 GB VRAM envelope.
- `model-lab/` currently includes Component 1 (Tokenizer & Experiment 01); Components 2–10 are planned on the independent research track.
- `apps/web/` and `apps/mobile/` remain scaffolded placeholders for Phases 15–16.
- `LEON-STORE-AI` is a separate retail video-analytics project and is never coupled to LEON Core.

## License

License not yet selected.
