# LEON — Phase 5: Model Router & AI Runtime Report

**Date:** 2027-01-01
**Phase Status:** `COMPLETED` (Stage II begun: hybrid AI runtime upgraded with granular timeouts, connection pooling, bounded retry/backoff, Ollama `/api/ps` & `keep_alive: 0` VRAM management, Vision VRAM coordination, and hardware-aware model selection)
**Git Baseline:** `main` @ `b642a65`
**Git Actions Taken in Phase 5:** None (no `git commit`, `git push`, or `tag` performed).

---

## 1. Phase 5 Audit Findings (Pre-Implementation Gaps)

Auditing `core/model_router/` and `configs/models.yaml` against Phase 5 requirements identified five concrete runtime gaps on our Fedora 45 hardware baseline (`Intel Core i7-12700H`, `16 GB RAM`, `NVIDIA RTX 4050 Laptop 6 GB VRAM`, Ollama + `qwen3:8b`):

1. **Flat timeouts & untuned HTTP pooling:** Both `OllamaClient` and `CloudProviderBase` passed a single flat `timeout` (risking 180 s hangs on TCP connect/pool stalls) without explicit `httpx.Limits` pool settings or resetting `self._client = None` in `aclose()`.
2. **No transient retry/backoff:** A temporary Ollama restart blip, transient socket reset, or HTTP `429`/`502`/`503`/`504` failed immediately before falling back or recovering.
3. **No explicit GPU VRAM unloading (`keep_alive: 0`) or `/api/ps` inspection:** Switching between local Ollama models or invoking Vision (`llava`/VLM) while `qwen3:8b` (~5.2 GB VRAM) remained loaded risked VRAM thrashing/OOM on 6 GB VRAM.
4. **Static hardware metadata without live `core.hardware` integration:** `HardwareLimitsConfig` held static numbers without checking live RAM/VRAM or declarative model resource footprints (`estimated_vram_mb`, `estimated_ram_mb`, `quantization`).
5. **No runtime diagnostics or on-demand unload API:** Core exposed `/api/v1/models` and `/api/v1/models/active`, but no endpoint to inspect live hardware/VRAM status or release loaded GPU models on demand.

---

## 2. Architecture & Enhancements Implemented

### 2.1 Granular Timeouts, Connection Pooling & Bounded Retry (`core/model_router/retry.py`)
- Added `RetryPolicy` (`max_retries`, `initial_backoff_seconds`, `max_backoff_seconds`, `backoff_multiplier`, `retry_on_timeout=False`, `retryable_status_codes=(429, 502, 503, 504)`), `build_httpx_timeout()`, `parse_retry_after()`, `is_retryable_error()`, `compute_backoff_seconds()`, and `execute_with_retry()`.
- Strictly retries **only** transient `ProviderConnectionError`, retryable HTTP statuses (`429`/`502`/`503`/`504`, honoring numeric `Retry-After` capped by `max_backoff_seconds`), and `ProviderTimeoutError` only when `retry_on_timeout=True`.
- Never retries `400`, `401`, `403`, `404` (`ModelNotFoundError`), `ProviderDisabledError`, `InvalidProviderResponseError`, or `ResourceBudgetError`.
- Streaming (`chat_stream` / `OpenAICompatibleProvider.stream`) retries **only** before the first chunk is yielded (zero mid-stream splicing).
- Both `OllamaClient._get_client()` and `CloudProviderBase._get_client()` now configure explicit `httpx.Limits` and granular `httpx.Timeout(connect, read, write, pool)`, and reset `self._client = None` in `aclose()`.

### 2.2 GPU VRAM Lifecycle & Model Unloading (`ollama_client.py`, `providers/ollama.py`, `router.py`, `routers/vision.py`)
- Added `OllamaClient.list_running_models()` (`GET /api/ps` -> `list[RunningModelInfo]`) and `OllamaClient.unload_model()` (`POST /api/generate` with `{"model": ..., "keep_alive": 0}`, best-effort non-fatal).
- Added `OllamaProvider.unload_model()`, `unload_all_models()`, `list_running_models()`, and automatic unloading (`auto_unload_on_switch=True` when `max_concurrent_local_models == 1`) under `_gpu_semaphore` whenever switching between distinct local models.
- Added `ModelRouter.unload_local_models()` and `ModelRouter.prepare_for_external_gpu_workload()`, and wired VRAM release into `POST /api/v1/vision/analyze` and `POST /api/v1/vision/chat` (`core/orchestrator/routers/vision.py`) so warm local LLMs are unloaded before competing VLM workloads.

### 2.3 Resource-Aware Model Selection (`core/model_router/resource_manager.py`, `configs/models.yaml`)
- Added `ModelResourceProfile`, `ResourceAssessment`, `ResourceBudgetError`, and `ResourceAwareSelector` backed by `core.hardware.read_hardware_snapshot()` (with injectable `snapshot_provider` for deterministic tests).
- Extended `configs/models.yaml` with declarative `model_profiles` (`qwen3:8b` Q4_K_M ~5200 MB VRAM / 1500 MB RAM; `qwen3:4b` Q4_K_M ~2900 MB VRAM / 1000 MB RAM), granular timeouts, pooling, and retry defaults while keeping `openai` and `openrouter` **disabled by default** (zero paid calls).
- Accounts for already-resident models in VRAM and reclaimable VRAM on switch; downgrades to lighter local models (staying local-first) or explicitly enabled fallbacks under memory pressure, or raises `ResourceBudgetError` (mapped cleanly to HTTP `503` in `POST /api/v1/chat` without polluting session history).

### 2.4 Core Runtime API Endpoints (`core/orchestrator/routers/system.py`)
- `GET /api/v1/models/runtime` — live RAM/VRAM snapshot, active route budget assessment, running Ollama models (`/api/ps`), hardware limits, and configured `model_profiles`.
- `POST /api/v1/models/unload` — explicitly unload local GPU models (`keep_alive: 0`) on demand.
- All 57 existing API endpoints remain 100% backward-compatible (total API surface: 59 API endpoints + 4 built-in FastAPI docs routes = 63 total).

---

## 3. Files Created and Modified

### Created (3)
- `core/model_router/retry.py`
- `core/model_router/resource_manager.py`
- `tests/unit/test_model_router_runtime.py` (8 comprehensive Phase 5 tests)

### Modified (18)
- `configs/models.yaml`
- `core/model_router/__init__.py`
- `core/model_router/config.py`
- `core/model_router/errors.py`
- `core/model_router/ollama_client.py`
- `core/model_router/providers/cloud_base.py`
- `core/model_router/providers/ollama.py`
- `core/model_router/router.py`
- `core/model_router/types.py`
- `core/orchestrator/main.py`
- `core/orchestrator/routers/conversation.py`
- `core/orchestrator/routers/system.py`
- `core/orchestrator/routers/vision.py`
- `core/orchestrator/schemas/__init__.py`
- `core/orchestrator/schemas/conversation.py`
- `tests/unit/test_core_architecture_refactoring.py`
- `docs/API.md`
- `docs/roadmap/DEVELOPMENT_ROADMAP.md`

---

## 4. Test & Verification Results (vs. Phase 4 Baseline: 214)

All automated checks ran inside `.venv` (`Python 3.13.18`, `pytest 9.2.0`) with zero new packages installed:

| Suite / Check | Phase 4 Baseline | Phase 5 Result | Delta |
| :--- | :---: | :---: | :---: |
| `.venv/bin/python -m compileall -q apps core modules scripts tests model-lab` | 0 errors | **0 errors** | — |
| `.venv/bin/pip check` | Clean | **No broken requirements found** | — |
| Model Router targeted suite (`test_model_router_runtime.py` + existing router/Ollama suites) | 19 passed | **`27 passed`** | **+8 passed** |
| Main LEON test suite (`QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`) | `207 passed, 1 skipped` | **`215 passed, 1 skipped`** (17.82s) | **+8 passed** |
| Model Lab suite (`model-lab/pytest.ini`) | `7 passed` | **`7 passed`** (9.23s) | — |
| Live Ollama integration (`LEON_RUN_INTEGRATION=1 .venv/bin/pytest tests/integration/test_ollama_integration.py -v`) | Not run in offline | **`1 passed`** (0.28s on real Fedora 45 host) | **+1 verified** |
| **Total Verified Passing Tests** | **214** | **223** | **+9** |

---

## 5. Remaining Scope & Next Phase

- **Streaming HTTP/SSE endpoint & Desktop streaming UI:** Intentionally scoped to **Phase 6 — Streaming Conversations** (`POST /api/v1/chat/stream` using the upgraded `ModelRouter.stream()`, cancellation/disconnect handling, and live token rendering in `ChatView`).
- **Live Ollama check:** Verified on the real Fedora 45 host (`LEON_RUN_INTEGRATION=1 .venv/bin/pytest tests/integration/test_ollama_integration.py -v` → **`1 passed in 0.28s`** against local Ollama + `qwen3:8b`).
