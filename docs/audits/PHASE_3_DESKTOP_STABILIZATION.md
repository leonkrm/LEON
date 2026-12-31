# LEON — Phase 3: Desktop Application Stabilization Report

**Date:** 2026-12-30  
**Phase Status:** `COMPLETED` (TD-02 resolved: zero blocking HTTP requests remain on the Qt main GUI thread; loading indicators, cancellation, reconnect UX, safe shutdown, and automated responsiveness tests implemented and verified)  
**Git Actions Taken:** None (no `git commit` or `git push` performed).

---

## 1. Original Findings & Root Cause (TD-02)

During Phase 0 auditing, **TD-02 (Synchronous Qt GUI Networking)** was confirmed across `apps/desktop/`:

- Every `LeonAPIClient` call in `apps/desktop/main_window.py` and all six widget views (`HomeView`, `ChatView`, `KnowledgeView`, `AgentsView`, `MemoryView`, `SettingsView`) executed synchronously on the Qt main GUI thread.
- Long-running operations — especially local `qwen3:8b` chat inference (`10–60 s`), PDF indexing/RAG Q&A, multi-step autonomous agent execution, and voice capture — froze the GNOME Wayland window, prevented view navigation, offered no active progress bar or in-flight cancellation, and risked leaving blocked I/O during window shutdown.

---

## 2. Async Architecture Implemented

1. **Qt Worker Infrastructure (`apps/desktop/workers.py`):**
   - `CancellationToken`: thread-safe `threading.Event` with `register_abort(callback)` hooks invoked immediately upon cancellation.
   - `TaskHandle`: tracks `task_id`, `label`, logical `key`, `cancel_token`, `done_event`, `result`, `error`, and `was_cancelled`.
   - `_FunctionWorker(QRunnable)` + `_WorkerSignals(QObject)`: runs blocking callables on a bounded `QThreadPool` (`max_threads=4`) and delivers `succeeded`, `failed`, `cancelled`, and `finished` signals back onto the Qt main GUI thread via queued signal connections (guarding `RuntimeError` if receivers are destroyed during shutdown).
   - `AsyncTaskRunner(QObject)`:
     - Emits `busy_changed(bool, str)` to drive the global loading bar.
     - Supports logical `key`-based superseding so rapid repeated actions (e.g., switching sessions or refreshing lists) cancel and discard stale out-of-order responses.
     - Provides `wait_for_handle()` / `wait_for_all()` pumping `QCoreApplication.processEvents()` for deterministic integration/E2E tests.
     - Provides `shutdown(timeout_ms=3000)` that marks shutdown, cancels all in-flight tokens, suppresses post-shutdown callbacks, and waits cleanly for the thread pool via `waitForDone()`.
   - Strictly depends only on Python stdlib + `PySide6.QtCore` (zero imports from `core/` or `modules/`, verified by AST architectural guard).

2. **Abortable HTTP Client (`apps/desktop/api_client.py`):**
   - Added `LeonRequestCancelledError(LeonAPIError)` and optional `cancel_token` keyword parameter across all 30+ API client methods.
   - Checks `cancel_token.is_cancelled` before and after every HTTP call.
   - When `LeonAPIClient` owns its transport (`_owns_client=True`) and a `cancel_token` is supplied, `_request()` allocates an isolated per-request `httpx.Client` and registers `ephemeral_client.close` as an abort hook on `cancel_token`, aborting only that request's socket cleanly without disturbing concurrent workers or injected `TestClient` instances.

3. **Main Window & All Six Views (`apps/desktop/main_window.py`, `apps/desktop/theme.py`, `apps/desktop/widgets/*.py`):**
   - **Global Busy Bar:** Added `busy_bar` (indeterminate `QProgressBar`, active task label, and global `Cancel` button) driven by `AsyncTaskRunner.busy_changed`, styled cleanly in both Dark and Light themes (`QFrame#BusyBar`, `QLabel#BusyLabel`).
   - **Connection Status & Recovery:** Added explicit `Reconnect` button under `connection_pill` in the left rail; `refresh_connection_status()` sets `"Connecting..."` immediately and updates asynchronously with `key="core_health"`.
   - **Inline Cancellation & Busy Guards:**
     - `ChatView`: added inline `cancel_send_btn`, composer busy lock during chat/voice listen, automatic restoration in `on_finally`, preservation of unsent prompt text on cancel/error, and `key="chat_load_session"` superseding.
     - `KnowledgeView`: added inline `cancel_btn` and async execution for document listing, ingestion, re-indexing, deletion, search, and grounded Q&A.
     - `AgentsView`: switched `progress_bar` to indeterminate mode during task execution/approval/denial, added `cancel_run_btn` for client-side request cancellation alongside existing `cancel_task_btn` for server-side task cancellation.
     - `HomeView`: consolidated all 6 dashboard endpoint fetches into a single background worker (`key="home_refresh"`).
     - `MemoryView` & `SettingsView`: moved all reads/writes/connection tests to `AsyncTaskRunner` with button guards restored in `on_finally`.
   - **Safe Shutdown (`closeEvent`):** `LeonMainWindow.closeEvent()` now calls `self.task_runner.shutdown(timeout_ms=3000)` before saving settings and closing `self.api`.

Static audit verification (`grep -rn "self\.api\." apps/desktop/main_window.py apps/desktop/widgets/`) confirmed **38 / 38** HTTP call sites run inside worker lambdas/functions with `cancel_token=token`; the only main-thread calls on `self.api` are local non-network `set_base_url()` and `close()`.

---

## 3. Files Created and Modified

### Created (2)
- `apps/desktop/workers.py` — `CancellationToken`, `TaskHandle`, `_FunctionWorker`, `AsyncTaskRunner`.
- `tests/unit/test_desktop_async_workers.py` — 7 unit tests covering off-main-thread execution, `busy_changed` signals, `key`-based stale-response superseding, cancellation abort hooks, error/`on_finally` guarantees, `LeonAPIClient` cancellation/ephemeral socket abort, and clean runner shutdown.

### Modified (12)
- `apps/desktop/__init__.py` — exported `LeonRequestCancelledError`.
- `apps/desktop/api_client.py` — added `LeonRequestCancelledError`, `cancel_token` propagation across all endpoints, and isolated per-request abortable `httpx.Client` handling.
- `apps/desktop/theme.py` — added Dark/Light stylesheet tokens for `QFrame#BusyBar` and `QLabel#BusyLabel`.
- `apps/desktop/main_window.py` — wired shared `AsyncTaskRunner`, global `busy_bar`, `reconnect_btn`, `wait_for_tasks()`, async `refresh_connection_status()`, and safe `closeEvent()` shutdown.
- `apps/desktop/widgets/home_view.py` — migrated dashboard refresh to a single background snapshot worker.
- `apps/desktop/widgets/chat_view.py` — migrated models, sessions, chat, language switching, and voice controls to async workers; added inline `cancel_send_btn` and composer busy state management.
- `apps/desktop/widgets/knowledge_view.py` — migrated list, ingest, reindex, delete, search, and ask operations to async workers; added inline `cancel_btn`.
- `apps/desktop/widgets/agents_view.py` — migrated refresh, run, approve, deny, cancel, and task detail fetches to async workers; added indeterminate progress bar and `cancel_run_btn`.
- `apps/desktop/widgets/memory_view.py` — migrated consent, entry listing/search, creation, and deletion to async workers.
- `apps/desktop/widgets/settings_view.py` — migrated refresh, connection test, active model switch, and global language save to async workers.
- `tests/integration/test_desktop_app_integration.py` — updated all 7 existing Desktop integration tests to exercise real `QThreadPool` execution via `wait_for_tasks()` / `wait=True`, and added 4 new Phase 3 GUI responsiveness, cancellation, reconnect, and shutdown-under-load integration tests.
- `tests/e2e/test_release_1_0_scenarios.py` — updated Desktop E2E Scenarios 1, 3–4, 6, and 7 to synchronize cleanly with real async Qt workers.

---

## 4. Test & Verification Results (vs. Phase 2 Baseline)

All commands were executed inside `.venv` (`Python 3.13.18`, `pytest 9.2.0`) with zero new packages installed:

| Suite / Check | Phase 2 Baseline | Phase 3 Result | Delta |
| :--- | :---: | :---: | :---: |
| `compileall -q apps core modules tests model-lab` | 0 errors | **0 errors** | — |
| `.venv/bin/pip check` | 0 broken deps | **No broken requirements found** | — |
| Main LEON suite (`QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`) | `179 passed, 1 skipped` | **`190 passed, 1 skipped`** (14.43s) | **+11 passed** |
| Live Ollama integration (`LEON_RUN_INTEGRATION=1`) | `1 passed` | **`1 passed`** (0.28s) | — |
| Model Lab suite (`model-lab/pytest.ini`) | `7 passed` | **`7 passed`** (3.46s) | — |
| **Total Verified Passing Tests** | **187** | **198** | **+11** |

### Specific Phase 3 Verification Highlights
- **GUI Non-Blocking Proof (`test_desktop_long_running_chat_keeps_ui_responsive_and_shows_loading_indicators`):** With a blocked `/api/v1/chat` request, `send_btn.click()` returned in `< 0.15s`, `busy_bar` and `cancel_send_btn` became visible, a `10ms` `QTimer` ticked continuously (`>= 3` ticks), and navigating `chat -> home -> chat` succeeded while the request remained in flight.
- **In-Flight Cancellation (`test_desktop_cancel_in_flight_chat_discards_stale_reply`):** Clicking `cancel_send_btn` mid-flight restored composer controls, hid `busy_bar` without triggering `error_banner`, preserved the user's prompt text in `message_input`, and dropped the late backend response.
- **Safe Shutdown (`test_desktop_close_during_inflight_request_shuts_down_cleanly`):** Calling `window.close()` while a slow chat request was active cancelled workers cleanly (`active_count == 0`), saved settings, and exited with zero crashes or `RuntimeError`s.
- **Architectural Isolation (`test_desktop_contains_zero_ai_business_logic_imports`):** Passed across all files including `apps/desktop/workers.py`.

---

## 5. Remaining Desktop Scope (Deferred by Roadmap)

- **Streaming token display:** Intentionally deferred to **Phase 6 (Streaming Conversations)** once `POST /api/v1/chat/stream` (SSE) is added to Core.
- **Vision, Integrations, Backup/Integrity, and Agent Kill Switch views:** Intentionally deferred to **Phase 13 (Desktop Experience)**.
- **Real Wayland live interactive visual check:** Automated verification ran headless under `QT_QPA_PLATFORM=offscreen`; manual launch via `.venv/bin/python scripts/run_desktop.py` (or `.venv/bin/python -m apps.desktop.main`) against live Core + `qwen3:8b` remains recommended whenever testing interactive Wayland UX.

---

## 6. Recommended Next Phase

Proceed to **Phase 4 — Core Architecture Refactoring**:
- Decompose monolithic `core/orchestrator/main.py` (2 656 LOC, 61 routes) into modular `routers/`, `schemas/`, `dependencies.py`, and `lifespan.py` while preserving 100% API compatibility and existing test coverage.
- Consolidate duplicated hardware RAM/VRAM probing (TD-06) and prompt-injection regex definitions (TD-07) cleanly before Phases 5–9 add streaming, enhanced memory, neural RAG, and persisted agents.
