# LEON — Technical Debt Register (Phase 0)

**Date:** 2026-12-30  
**Scope:** Confirmed technical debt, code duplication, structural bottlenecks, and missing production hardening across `~/LEON`.

---

## 1. High-Priority Technical Debt

| ID | Area | File(s) | Description | Impact | Planned Resolution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TD-01** | Monolithic Orchestrator | `core/orchestrator/main.py` (2 656 LOC, 61 routes) | All routes, Pydantic schemas, serializers, DI getters, and `lifespan` live in a single file. | High maintenance cost, merge conflicts, harder targeted testing. | **Phase 4:** Split into `routers/`, `schemas/`, `dependencies.py`, `lifespan.py` preserving all contracts. |
| **TD-02** | Synchronous Qt GUI Networking | `apps/desktop/api_client.py`, `apps/desktop/widgets/*.py` | Every API call executes synchronously on the main Qt UI thread. | GUI freezes for 10–60s during local `qwen3:8b` inference or large PDF ingestion; no in-flight cancellation. | **Phase 3:** Introduce `QThreadPool` / `QRunnable` async workers, loading indicators, and cancellation. |
| **TD-03** | Unexposed Streaming Pipeline | `core/model_router/providers/ollama.py`, `core/orchestrator/main.py`, `apps/desktop/widgets/chat_view.py` | `AIProvider.stream()` and `ModelRouter.stream()` exist, but FastAPI exposes no SSE endpoint and Desktop renders only full responses. | Poor perceived latency on 8B local responses. | **Phase 6:** Add `POST /api/v1/chat/stream` (SSE) and Desktop streaming display. |
| **TD-04** | Unpersisted Agent Tasks & Heuristic Planner | `modules/agent/state.py`, `history.py`, `permissions.py`, `agents.py` | Agent tasks, pending approvals, and audit logs live strictly in RAM; `TaskPlanner` relies on keyword heuristics. | Restarting LEON wipes task history and pending approvals; limited autonomous decomposition. | **Phase 9:** Persist tasks/audit in SQLite and add validated LLM-assisted planning. |
| **TD-05** | Non-Neural Default RAG Embeddings | `modules/knowledge/embeddings.py`, `vector_store.py` | Default `LocalMultilingualEmbeddingProvider` uses CPU feature hashing (`leon-multilingual-hash-384`); retrieval runs a full Python linear scan over SQLite rows. | Weak synonym & cross-lingual (`en` -> `ru`) retrieval; scaling bottleneck beyond ~20k chunks. | **Phase 8:** Evaluate CPU neural embeddings (`multilingual-e5-small` / `bge-m3`), add DOCX/HTML, evaluate hybrid BM25+vector search. |

---

## 2. Medium-Priority Duplication & Coupling

| ID | Area | Duplicated Locations | Description | Planned Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **TD-06** | Hardware RAM/VRAM Probing (5x) | `modules/knowledge/hardware.py`, `modules/speech/hardware.py`, `modules/vision/resource_guard.py`, `modules/agent/tools/system_tools.py`, `model-lab/lab_utils/resources.py` | Repeated `/proc/meminfo` and `nvidia-smi` parsing implementations. | **Phase 4 / 5:** Consolidate into shared `core/hardware.py` (keep `model-lab/lab_utils/` isolated by design). |
| **TD-07** | Prompt Injection Regexes (4x) | `core/security/prompt_guard.py`, `modules/knowledge/security.py`, `modules/agent/security.py`, `modules/vision/service.py` | Overlapping prompt-injection and delimiter-sanitization regex tables. | **Phase 4:** Centralize shared patterns in `core/security/prompt_guard.py` (or inject guard policy into modules to preserve module decoupling). |
| **TD-08** | Secret Redaction Patterns (2x) | `modules/memory/security.py`, `core/security/logging_filter.py` | Nearly identical secret-detection regex patterns maintained in two places. | **Phase 1 / 4:** Share a canonical secret pattern registry or keep synced via shared contract test. |
| **TD-09** | Core -> Module Direct Imports | `core/conversation/manager.py` -> `modules.memory`, `core/language/service.py` -> `modules.memory`, `modules/speech/language_bridge.py` -> `core.language` | Minor concrete imports instead of `Protocol` interfaces (no cycles exist). | **Phase 4:** Introduce thin protocol interfaces in `core/` for clean Dependency Inversion. |
| **TD-10** | Missing Desktop Screens for Stages 9–10 | `apps/desktop/widgets/` | No GUI views for Vision, Integrations, Database Backups/Integrity, Agent Kill Switch, or API token auth. | **Phase 13 (and Phase 1 for token header):** Add missing views cleanly using existing `LeonAPIClient`. |

---

## 3. Repository Hygiene & Low-Priority Debt

- **TD-11 (Uncommitted Working Tree):** 6 modified files + 183+ untracked files sitting above initial commit `f7050d5` (**Phase 2**).
- **TD-12 (Legacy Artifacts):** `core/model_router/ollama_client.py.bak` and `core/orchestrator/main.py.bak` remain on disk (ignored by `.gitignore`; preserved per policy) alongside 14 redundant `.gitkeep` files inside populated directories.
- **TD-13 (Missing CI/Linting/Typechecking):** No GitHub Actions workflow, `ruff`, `mypy`, or `pip-audit` configured (**Phase 19**).
- **TD-14 (Third-Party Deprecation Warning):** `StarletteDeprecationWarning` from `fastapi/testclient.py` (`httpx` vs `httpx2` notice in Starlette `1.11.2`).
