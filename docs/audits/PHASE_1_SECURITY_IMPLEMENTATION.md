# LEON — Phase 1: Security & Data Protection Implementation Report

**Date:** 2026-12-30  
**Phase Status:** `COMPLETED` (all SEC-01 through SEC-05 fixes implemented, verified on host, and covered by automated tests)  
**Git Actions Taken:** None (no `git commit` or `git push` performed).

---

## 1. Original Security Findings (from Phase 0)

| ID | Severity | Finding |
| :--- | :---: | :--- |
| **SEC-01** | **HIGH** | Local `data/` directory had mode `0777` (world-writable) and SQLite files (`data/leon_memory.db`, `data/leon_knowledge.db`, plus `-wal`/`-shm`) had mode `0644` (world-readable). |
| **SEC-02** | **HIGH** | Local `.env` had mode `0644` (world-readable) and `core/config.py` emitted no warning when `.env` had permissive group/other bits. |
| **SEC-03** | **MEDIUM** | `apps/desktop/settings_store.py` wrote private UI config with default umask (`0644`/`0755`), and `core/reliability/backup.py` created quarantined pre-restore DB copies via `shutil.copy2` preserving weak `0644` permissions. |
| **SEC-04** | **MEDIUM** | `apps/desktop/api_client.py` had no support for sending Core API tokens (`Authorization: Bearer` / `X-LEON-API-Key`), preventing Desktop from connecting when `LEON_API_TOKEN` is enabled. |
| **SEC-05** | **MEDIUM** | `GET /health` (and `GET /`) returned detailed internal metadata (`provider`, `model`, `providers` inventory, `memory`, `env`, `version`) to unauthenticated callers even when `LEON_API_TOKEN` or `LEON_ALLOW_LAN=true` was active. |

---

## 2. Root Causes

1. **SEC-01:** `SQLiteMemoryRepository._connect()` (`modules/memory/sqlite_repository.py`) and `SQLiteVectorStore._connect()` (`modules/knowledge/vector_store.py`) created parent directories via `mkdir(parents=True, exist_ok=True)` and opened SQLite files via `sqlite3.connect()` using process default umask without applying `0700`/`0600` or securing WAL/SHM sidecars after `PRAGMA journal_mode = WAL` and initial schema commit.
2. **SEC-02:** `load_settings()` in `core/config.py` called `load_dotenv()` directly without inspecting `lstat()` mode bits on `.env`.
3. **SEC-03:** `DesktopSettingsStore.save()` used `Path.write_text()` with default umask instead of atomic `0600` file creation; `DatabaseBackupManager.restore_backup()` copied the existing target DB to quarantine without enforcing `0600` or `0700` on the target parent directory.
4. **SEC-04:** `LeonAPIClient` did not read `LEON_API_TOKEN` or accept an explicit token argument, did not attach `Authorization: Bearer` headers, and did not scrub accidental token echoes from error strings.
5. **SEC-05:** `APIAccessControlMiddleware` exempted `/` and `/health` from authentication so liveness checks work, while `root()` and `health()` in `core/orchestrator/main.py` unconditionally returned full diagnostic payloads regardless of whether API authentication was enabled or satisfied.

---

## 3. Files Created and Modified

### Created (1)
- `core/security/permissions.py` — owner-checked `ensure_private_directory()`, `ensure_private_file()`, `ensure_sqlite_permissions()`, and read-free `audit_private_file_permissions()`.

### Modified (9)
- `core/security/__init__.py` — exported new permission and token-validation helpers.
- `core/security/middleware.py` — added `is_token_authorized()`, `extract_token_from_mapping()`, and `scope["state"]["api_authenticated"]` while keeping the exact existing `Authorization: Bearer` / `X-LEON-API-Key` contract.
- `core/config.py` — added `audit_private_file_permissions()` warning in `load_settings()` (never reading or printing `.env` contents) plus optional `env_file_path` parameter for isolated testing.
- `core/orchestrator/main.py` — added `_is_privileged_status_caller()` gating detailed fields on `GET /health` and `GET /` when `LEON_API_TOKEN` or `LEON_ALLOW_LAN=true` is configured.
- `core/reliability/backup.py` — enforced `0700` on restore target directories and `0600` on staged, restored, and quarantined pre-restore database files.
- `modules/memory/sqlite_repository.py` — pre-created new SQLite DB files with `os.open(..., 0o600)`, enforced `0700` on safe owned parent directories, and enforced `0600` on `.db`, `-wal`, and `-shm` after WAL activation and schema initialization (zero imports from `core/`).
- `modules/knowledge/vector_store.py` — same `0700`/`0600` protection for new/opened Knowledge SQLite databases and WAL/SHM sidecars (zero imports from `core/`).
- `apps/desktop/settings_store.py` — enforced `0700` on private config directory and atomic `0600` write (`os.open(..., 0o600)` + `os.replace`) for `desktop_settings.json` (zero imports from `core/`).
- `apps/desktop/api_client.py` — added optional `api_token` parameter with `LEON_API_TOKEN` env fallback, `Authorization: Bearer` header injection, safe `__repr__` (`auth_configured=...` only), and token scrubbing in `LeonAPIError` / `LeonConnectionError`.
- `tests/security/test_security_controls.py` — added 5 dedicated Phase 1 security tests covering SEC-01 through SEC-05.

---

## 4. Exact Changes Summary

- **Directory chmod safety guard:** Every private-directory `chmod(0o700)` verifies `stat.S_ISDIR`, `st_uid == os.getuid()`, no sticky bit (`S_ISVTX`), and excludes `/`, `/tmp`, and `$HOME` so shared system directories are never altered.
- **SQLite creation race avoidance:** New database files are pre-created with mode `0o600` via `os.open(O_CREAT | O_RDWR, 0o600)` before `sqlite3.connect()`, and `.db`, `-wal`, `-shm` are hardened both after `PRAGMA journal_mode = WAL` and after schema `COMMIT`.
- **Token handling:** `LeonAPIClient` never writes tokens to `desktop_settings.json`, never prints them in `repr()`, and replaces any token echo with `[REDACTED_TOKEN]` in exception messages.
- **Minimal unauthenticated liveness:** When `LEON_API_TOKEN` is set (or `LEON_ALLOW_LAN=true`), unauthenticated `GET /health` returns `{"leon_core": "running", "status": "ok"}` and unauthenticated `GET /` returns `{"name": "LEON", "status": "running"}`. Callers presenting a valid `Authorization: Bearer` or `X-LEON-API-Key` token receive full diagnostics.

---

## 5. Host Permission Verification

Verified ownership (`1000:1000 leonkerim:leonkerim`) and regular file/directory types before applying explicit per-path `chmod` (no broad globs, no data deleted):

| Path | Before Phase 1 | After Phase 1 | Ownership & Integrity |
| :--- | :---: | :---: | :--- |
| `.env` | `644` | **`600`** | `1000:1000 leonkerim:leonkerim` (regular file; contents never printed) |
| `data` | `777` | **`700`** | `1000:1000 leonkerim:leonkerim` (directory) |
| `data/leon_memory.db` | `644` | **`600`** | `1000:1000`, `PRAGMA integrity_check`: `ok` |
| `data/leon_memory.db-wal` | `644` | **`600`** | `1000:1000` |
| `data/leon_memory.db-shm` | `644` | **`600`** | `1000:1000` |
| `data/leon_knowledge.db` | `644` | **`600`** | `1000:1000`, `PRAGMA integrity_check`: `ok` |
| `data/leon_knowledge.db-wal` | `644` | **`600`** | `1000:1000` |
| `data/leon_knowledge.db-shm` | `644` | **`600`** | `1000:1000` |

Preserved untouched: `core/model_router/ollama_client.py.bak`, `core/orchestrator/main.py.bak`, all `.gitkeep` files, all user data.

---

## 6. Test Results (Compared Against Phase 0 Baseline)

| Suite / Check | Phase 0 Baseline | Phase 1 Result | Delta |
| :--- | :--- | :--- | :--- |
| **Python Compilation (`py_compile`)** | `153 / 153` OK | **`154 / 154` OK** | `+1` (`core/security/permissions.py`) |
| **Dependency Check (`.venv/bin/pip check`)** | `No broken requirements found.` | **`No broken requirements found.`** | `0` new packages installed |
| **Main LEON Suite (`QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`)** | `174 passed, 1 skipped` | **`179 passed, 1 skipped`** (`10.34s`) | **`+5` new Phase 1 security tests** |
| **Live Ollama + Qwen 3 8B (`LEON_RUN_INTEGRATION=1`)** | `1 passed` | **`1 passed`** (`0.22s`) | Unchanged (`PASS`) |
| **Model Lab Suite (`.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v`)** | `7 passed` | **`7 passed`** (`5.50s`) | Unchanged (`PASS`) |
| **Grand Total Verified** | `182 passed, 0 failed` | **`187 passed, 0 failed`** | **`+5` passed, `0` regressions** |

New security tests added in `tests/security/test_security_controls.py`:
- `test_sec01_sqlite_memory_and_knowledge_permissions_and_wal_mode` — PASS
- `test_sec02_env_file_permission_warning_without_exposing_secrets` — PASS
- `test_sec03_desktop_settings_and_backup_quarantine_permissions` — PASS
- `test_sec04_desktop_api_client_token_header_and_redaction` — PASS
- `test_sec05_health_and_root_hide_internal_metadata_when_unauthenticated` — PASS

---

## 7. Remaining Security Risks (Out of Phase 1 Scope)

- **SEC-06 (Medium):** No HTTP-level per-IP rate limiting on Core endpoints (planned before LAN/Web exposure in Phase 15 / 19).
- **SEC-07 (Medium):** No automated dependency CVE scanner (`pip-audit`) in CI yet (Phase 19).
- **SEC-08 (Low-Medium):** SQLite databases remain unencrypted at rest (mitigated by `0700`/`0600` filesystem permissions + Fedora host disk encryption; optional DB encryption deferred to Phase 18).
- **SEC-09 (Low):** No TLS termination inside Uvicorn (mandatory reverse proxy documented for any `LEON_ALLOW_LAN=true` deployment).
- **Desktop Token UX:** `LeonAPIClient` now automatically supports `LEON_API_TOKEN` via environment and constructor injection; an optional masked token input field in Desktop `SettingsView` can be considered in Phase 13 without storing plaintext secrets on disk.

---

## 8. Backward Compatibility Assessment

- **100% backward-compatible for default local loopback usage:** When `LEON_API_TOKEN` is unset and `LEON_ALLOW_LAN=false`, `GET /`, `GET /health`, and all `/api/v1/*` routes behave identically to Phase 0.
- **SQLite WAL concurrency preserved:** Verified `PRAGMA journal_mode = wal` and concurrent multi-request tests (`179 passed`).
- **Architectural decoupling preserved:** AST independence tests for `apps/desktop/`, `modules/vision/`, `modules/integrations/`, and `model-lab/` all continue to pass.

---

## 9. Git Status

- Branch `main` remains at `f7050d5` (zero commits or pushes performed).
- Tracked modified files: `6` (`.gitignore`, `README.md`, 4 files in `docs/architecture/`).
- New/untracked files include `core/security/permissions.py` and `docs/audits/PHASE_1_SECURITY_IMPLEMENTATION.md` alongside the uncommitted Stages 0–11 & Model Lab working tree.
- `.env`, `data/`, `*.db`, `*.bak` remain strictly excluded via `.gitignore`.

---

## 10. Recommended Next Phase

Proceed to **Phase 2 — Git & Release Management**:
- Audit all tracked, untracked, and ignored files across the working tree.
- Verify secret/user-data exclusions and clean release boundaries.
- Create `docs/development/GIT_WORKFLOW.md` and `docs/releases/RELEASE_NOTES.md`.
- Prepare an explicit file-by-file proposed commit list for your approval before any `git commit` or `git push`.
