# LEON — Phase 0 Complete Repository Audit

- **Audit Date:** 2026-12-30
- **Repository:** `https://github.com/leonkrm/LEON.git` (`~/LEON`)
- **Branch / HEAD:** `main` at `f7050d5` (`chore: initialize LEON architecture`)
- **Audit Mode:** Strict read-only inspection of source code, permissions, configuration, dependencies, Git status, and automated test results. No application code or dependencies were modified.

---

## 1. Environment & Runtime State

| Item | Verified Reality |
| :--- | :--- |
| **OS / Session** | Fedora release 45 (`Linux 7.3.11-300.fc45.x86_64`), GNOME Wayland |
| **CPU** | 12th Gen Intel Core i7-12700H (14 cores / 20 threads) |
| **RAM / Swap** | 15 GiB RAM (5.1 GiB available), 8.0 GiB Swap (6.7 GiB free) |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU — 6141 MiB VRAM (9 MiB used, 5814 MiB free), driver `620.85.02` |
| **Python** | System `/usr/bin/python3` = `3.15.3`; project `.venv/bin/python` = `3.13.18` |
| **Dependencies** | 35 packages installed in `.venv`; `.venv/bin/pip check` -> `No broken requirements found.` |
| **Ollama** | `/usr/local/bin/ollama` v`0.40.26`, running on `127.0.0.1:11434` |
| **Local Models Installed** | `qwen3:8b` (`500a1f067a9f`, `5.2 GB`, Q4_K_M) only — no VLM (`qwen2.5vl`) or embedding model (`bge-m3`) pulled |
| **System Speech Tools** | `/usr/bin/espeak-ng`, `/usr/bin/pw-record`, `/usr/bin/pw-play` installed; `piper` and `faster-whisper` NOT installed |
| **Runtime SQLite DBs** | `data/leon_memory.db` (`healthy=True`, `ok`), `data/leon_knowledge.db` (`healthy=True`, `ok`) |
| **Desktop Settings File** | `~/.config/leon/desktop_settings.json` not currently present on disk |

---

## 2. Git Status Summary

- **Branches:** single branch `main` tracking `origin/main` at `f7050d5` (1 commit total in repository history).
- **Tracked Modified Files (6):** `.gitignore`, `README.md`, `docs/architecture/{AGENT,LEON_LLM,MEMORY,SYSTEM_ARCHITECTURE}.md`.
- **Untracked Non-Ignored Files:** `183` files (plus `docs/audits/*` and `docs/roadmap/*` created in Phase 0) spanning `core/`, `modules/`, `apps/desktop/`, `configs/`, `docs/`, `model-lab/`, `scripts/`, `tests/`, `requirements*.txt`, `.env.example`, `pytest.ini`.
- **Tracked Sensitive Files:** None (`0` tracked `.env`, `.db`, `.bak`, or key files).
- **Ignored Local Files Present on Disk:** `.env` (`190 B`), `data/leon_{memory,knowledge}.db` (+ `-wal`/`-shm`), `core/model_router/ollama_client.py.bak`, `core/orchestrator/main.py.bak`, `.venv/`.

---

## 3. Subsystem Verification Matrix

Classification follows Section 7 of the Master Development Prompt (`NOT STARTED`, `IN PROGRESS`, `IMPLEMENTED`, `UNIT TESTED`, `INTEGRATION TESTED`, `HARDWARE VERIFIED`, `COMPLETED`):

| Subsystem | Location | Files / LOC | Status | Verified Capabilities | Incomplete / Unverified Areas |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Core Orchestrator & Config** | `core/orchestrator/main.py`, `core/config.py` | 3 / 2 850 | `INTEGRATION TESTED` | 61 FastAPI routes, lifespan cleanup, DI, Pydantic v2, config validation | Monolithic `main.py` (2 656 LOC); no SSE streaming route; no `.env` permission warning |
| **Conversation System** | `core/conversation/manager.py` | 2 / 382 | `HARDWARE VERIFIED` | Sessions, `404` on unknown ID, per-session `asyncio.Lock`, context limits, SQLite sync | Char-based context trimming (not token-exact); direct import of `modules.memory` |
| **Persistent Memory** | `modules/memory/` | 9 / 2 330 | `INTEGRATION TESTED` | `MemoryRepository` interface, SQLite + 2 migrations, consent, secret block/redact, restart recovery | Substring `LIKE` search (no FTS5/semantic ranking); live DB created with `0644` perms |
| **Hybrid Model Router** | `core/model_router/` | 10 / 1 964 | `HARDWARE VERIFIED` (local) / `INTEGRATION TESTED` (cloud mock) | `AIProvider` contract, `OllamaProvider` (GPU semaphore=1), live `qwen3:8b`, cloud adapter, fallback | `stream()` exists in router/provider but not exposed in HTTP/GUI; live cloud API untested (paid policy) |
| **Multilingual System** | `core/language/` | 7 / 1 185 | `INTEGRATION TESTED` | `ru/kk/en/ko/zh` detection (`lingua` + script heuristics), code-switching, user/session locking, `uz` planned | Live conversational quality across all 5 languages on `qwen3:8b` not systematically benchmarked |
| **Knowledge & RAG** | `modules/knowledge/` | 12 / 2 247 | `INTEGRATION TESTED` | PDF/TXT/MD loaders, chunker, SQLite vector store, RAG + verified page citations, injection guard | Default embeddings are CPU feature-hashing (not neural dense); no DOCX/HTML; linear Python scan |
| **Autonomous Agents** | `modules/agent/` | 16 / 2 809 | `INTEGRATION TESTED` | Research/Coding/File/System agents, real tools, `WorkspaceGuard`, approvals, cancel, Kill Switch | Heuristic keyword `TaskPlanner` (no LLM planner); task/audit state in RAM only (not persisted) |
| **Speech System** | `modules/speech/` | 12 / 1 806 | `IN PROGRESS` (`HARDWARE VERIFIED` for `espeak-ng` TTS only) | Real `espeak-ng` WAV synthesis on 5 languages, WAV validator, wake word «Леон», memory guard | `faster-whisper` and `piper` not installed; physical PipeWire microphone not tested on real speech |
| **Desktop Application** | `apps/desktop/` | 13 / 2 758 | `HARDWARE VERIFIED` (core screens) / `IN PROGRESS` (async & Stage 9–10 UI) | Live Wayland PySide6 GUI, 6 screens, Dark/Light themes, 0 backend imports (AST verified) | Synchronous HTTP calls block GUI thread; no streaming UI; no Vision/Integrations/Backup/Kill-Switch UI; no API token header |
| **Vision Module** | `modules/vision/` | 9 / 1 436 | `INTEGRATION TESTED` (local) / `UNIT TESTED` (VLM mock) | Real PNG/JPEG/WEBP validation, bomb guard, 0-VRAM features, chat context, default-deny camera/CV contracts | No VLM installed in Ollama (`qwen2.5vl:7b` absent) — VLM tested with `MockTransport` only |
| **Integrations** | `modules/integrations/` | 6 / 1 024 | `INTEGRATION TESTED` | Unified `Integration` contract (`api`, `external_service`, `local_app`, `device`), permissions, rate/concurrency limits | No declarative `configs/integrations.yaml` loader or Desktop UI |
| **Security & Reliability** | `core/security/`, `core/reliability/` | 7 / 983 | `INTEGRATION TESTED` | Loopback/LAN guard, token auth, body size limit, log redaction, `SafeLocalFileGuard`, online SQLite backup/restore | Host `data/` is `0777`, `data/*.db` `0644`, `.env` `0644`; no `pip-audit`; no per-IP HTTP rate limit |
| **Model Lab** | `model-lab/` | 9 / 1 166 | `IN PROGRESS` (1 / 10) | `lab_utils` RAM/VRAM/time telemetry + Component 1 (`CharTokenizer` & `ByteBPETokenizer`) + Experiment 01 | Components 2–10 (`datasets`, `transformer`, `pretraining`, `finetuning`, etc.) are `NOT STARTED` (`.gitkeep`) |
| **Web Application** | `apps/web/` | 0 / 0 | `NOT STARTED` | Directory placeholder only | Full frontend & auth integration pending (Phase 15) |
| **Mobile Application** | `apps/mobile/` | 0 / 0 | `NOT STARTED` | Directory placeholder only | Full mobile client pending (Phase 16) |

---

## 4. Automated Test & Verification Baseline

All safe checks executed cleanly in `.venv` (`Python 3.13.18`):
- **Python bytecode compilation:** `153 / 153` files passed (`0` errors).
- **Package imports:** `16 / 16` core/module/desktop packages imported cleanly.
- **Dependency consistency (`.venv/bin/pip check`):** `No broken requirements found.`
- **LEON Test Suite (`QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`):** **`174 passed, 1 skipped`** (`9.69s`, `0` failures).
- **Live Ollama + Qwen 3 8B Check (`LEON_RUN_INTEGRATION=1`):** **`1 passed`** (`0.18s`).
- **Model Lab Suite (`.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v`):** **`7 passed`** (`5.94s`).
- **Total Verified Passing Tests:** **`182 / 182`** (`0` failures).

---

## 5. Documentation vs Implementation Drift

- `README.md` and `docs/API.md` accurately match the current 61 routes and v`1.0.0` backend.
- **Minor drift found:**
  - `README.md` states `chmod 600 .env`, but actual host `.env` is currently `0644` and `data/` is `0777`.
  - `docs/architecture/SYSTEM_ARCHITECTURE.md` describes Desktop as strictly non-blocking/minimalist, but does not yet warn that Desktop HTTP calls are currently synchronous on the Qt GUI thread.
  - `docs/API.md` documents `LEON_API_TOKEN`, but `apps/desktop/api_client.py` does not yet expose an API token field to authenticate against token-protected Core instances.
  - `docs/research/` and `docs/experiments/` are empty/absent at root (Model Lab artifacts currently live under `model-lab/docs/` and `model-lab/experiments/`).
