# LEON — Security & Reliability Audit Report (Stage 10)

**Scope:** Full audit and hardening across Core (`core/`), Modules (`modules/memory`, `modules/knowledge`, `modules/agent`, `modules/speech`, `modules/vision`, `modules/integrations`), Desktop (`apps/desktop/`), configuration, and dependencies.  
**Target Environment:** Fedora 45 GNOME Wayland, Python 3.13.18, 16 GB RAM, RTX 4050 Laptop (6 GB VRAM), local-first deployment.

---

## 1. Audit Summary Across All 15 Security Areas

| # | Area | Status | Key Controls & Stage 10 Hardening |
| :- | :--- | :--- | :--- |
| 1 | Configuration Management | **Hardened** | `core/config.py` validates all bounds and refuses non-loopback `LEON_API_HOST` unless `LEON_ALLOW_LAN=true` and `LEON_API_TOKEN` (>= 16 chars) are explicitly set. `.env.example` documents safe defaults. |
| 2 | API Key Storage | **Verified** | Zero hardcoded keys in repo or `configs/models.yaml`. Cloud providers and external integrations read secrets strictly from env vars (`api_key_env`, `secret_env_var`). `.gitignore` excludes `.env`, `.env.*`, `secrets/`. |
| 3 | User Data Protection | **Hardened** | Memory module rejects plaintext secrets (`SecretDetectedError`) and redacts credentials in chat history (`modules/memory/security.py`). Backup directories use `0700` and backup DBs use `0600`. |
| 4 | API Access Control | **Hardened** | Added `APIAccessControlMiddleware` (`core/security/middleware.py`): blocks non-loopback callers (`403`) by default, enforces constant-time `hmac.compare_digest` Bearer / `X-LEON-API-Key` auth when configured or in LAN mode (`401`), and adds security headers (`nosniff`, `DENY`, `no-referrer`, `no-store`). |
| 5 | Input Validation | **Verified** | Strict Pydantic v2 validation across all API routes (`min_length`, `max_length`, `ge`/`le`, `extra="forbid"` on all agent tool schemas, language/format normalization). |
| 6 | File Operation Safety | **Hardened** | Added `SafeLocalFileGuard` (`core/security/file_guard.py`) on Knowledge & Vision `file_path` endpoints (blocks `/etc`, `/proc`, `/sys`, `/root`, `.ssh`, `.gnupg`, `.env*`, `*.key`, `*.pem`, null bytes, and **symlink escapes** -> `403`). Agent file tools remain confined by `WorkspaceGuard`. |
| 7 | Agent Tools Security | **Hardened** | Permanent blocklist (`shell`, `bash`, `rm`, `delete_file`, `git_push`, `pip_install`, etc.), read/write separation, explicit confirmation gate for writes, AND new **Emergency Kill Switch** (`POST /api/v1/agents/disable` / `enable`, cancels active tasks, denies pending approvals, blocks execution with `503`). |
| 8 | Prompt Injection | **Hardened** | Multi-layer defense: Knowledge RAG excerpt fences + citation validation; Agent tool output sanitization + injection flags; Vision OCR fence sanitization (`_sanitize_visual_text`); External API data wrapper (`core/security/prompt_guard.py`). |
| 9 | Request Size Limits | **Hardened** | Added `RequestSizeLimitMiddleware` (`core/security/middleware.py`) enforcing `LEON_MAX_REQUEST_MB` (default `16 MB`) on both `Content-Length` and streamed body chunks -> `413 Payload Too Large`. |
| 10 | Timeouts | **Verified** | Bounded timeouts across Ollama (`180s`), cloud providers (`60s`), Vision (`90s`), Agent tools (`10s–30s`), CV pipeline stages (`10s`), and Integrations (`15s` default). |
| 11 | Error Handling | **Verified** | Normalized HTTP status mapping (`400`, `401`, `403`, `404`, `413`, `415`, `422`, `429`, `502`, `503`, `504`); no raw stack traces leaked to clients; failed turns roll back clean state. |
| 12 | Logging Security | **Hardened** | Added `SecretRedactingFilter` (`core/security/logging_filter.py`) attached to root, `core`, `modules`, `apps`, `uvicorn`, and `httpx` loggers to scrub API keys, Bearer tokens, private keys, passwords, and credential URIs. |
| 13 | Backups | **Added** | Added `DatabaseBackupManager` (`core/reliability/backup.py`) using SQLite online `Connection.backup()`, SHA-256 checksum `manifest.json`, pre-backup integrity verification, and restrictive `0700`/`0600` permissions (`POST/GET /api/v1/system/backups`). |
| 14 | Database Recovery | **Added** | Added `/api/v1/system/integrity` (`PRAGMA integrity_check`), `/api/v1/system/backups/{id}/verify`, and `/api/v1/system/backups/{id}/restore` (verifies backup before closing live services, quarantines corrupted DB as `.pre_restore_*.bak`, removes stale `-wal`/`-shm`, performs atomic `os.replace`, and reinitializes services). |
| 15 | Dependencies & Vulnerabilities | **Audited** | All installed packages are current Python 3.13 releases (`fastapi 0.170.3`, `starlette 1.11.2`, `httpx 0.29.0`, `pydantic 2.14.4`, `PyYAML 6.0.5`, `pypdf 7.4.2`, `Pillow 12.3.0`, `PySide6-Essentials 6.12.1`, `uvicorn 0.58.0`); `pip check` reports zero broken requirements; static scan confirmed zero `shell=True`, `yaml.load()`, `pickle`, or unsafe SQL interpolation. |

---

## 2. Critical & High Gaps Found and Fixed During Stage 10

1. **Unprotected API on LAN Binding (High -> Fixed):** Added `Settings` startup validation rejecting non-loopback hosts without `LEON_ALLOW_LAN=true` + strong `LEON_API_TOKEN`, plus `APIAccessControlMiddleware`.
2. **Missing Global HTTP Body Size Limit (High -> Fixed):** Added `RequestSizeLimitMiddleware` preventing unbounded RAM buffering before JSON/Pydantic parsing.
3. **Unvalidated `file_path` in Knowledge & Vision APIs (High -> Fixed):** Added `SafeLocalFileGuard` resolving symlinks and blocking OS/credential paths with HTTP `403`.
4. **Missing Secret Redaction in Python Logging (High -> Fixed):** Added global `SecretRedactingFilter` across LEON and ASGI loggers.
5. **Missing Agent Emergency Kill Switch (High -> Fixed):** Added `AgentOrchestrator.disable()` / `enable()` + `/api/v1/agents/disable`, `/enable`, `/status`.
6. **Missing Backup & Corruption Recovery (High -> Fixed):** Implemented `DatabaseBackupManager` with online SQLite backup, SHA-256 verification, tamper rejection, quarantine, and atomic restore.
7. **Vision OCR Fence Escape Risk (Medium -> Fixed):** Sanitized `[END VISUAL INPUT]` / `</system>` markers in `VisionService.format_conversation_context`.

---

## 3. Reliability Scenarios Verified

All 9 target reliability scenarios are covered by automated non-destructive tests (`tests/reliability/test_reliability_and_recovery.py`, `tests/security/test_security_controls.py`, and module suites):

- **Ollama restart & connection loss:** `/health` transitions to `unavailable`, `/api/v1/chat` returns `502` without corrupting history, and seamlessly resumes once Ollama recovers.
- **LEON restart:** Persistent SQLite sessions, history, language preferences, and indexed documents survive full shutdown/startup cycles.
- **Database corruption & recovery:** Corrupted live DB detected via `PRAGMA integrity_check`, refused for backup (`409`), quarantined and atomically restored from verified backup; tampered backups rejected (`422`).
- **Task interruption:** Individual cancellation and global agent kill-switch cancel active/pending tasks cleanly with zero partial file writes.
- **External provider failure:** Automatic fallback to configured secondary provider without crashing LEON Core.
- **Low memory / resource exhaustion:** `VisionResourceGuard` and `SpeechMemoryGuard` enforce RAM/VRAM ceilings; `IntegrationManager` enforces rate, concurrency, and response byte caps.
- **Long requests:** Provider and integration timeouts cleanly map to HTTP `504` without deadlocking session locks.
- **Concurrent requests:** Parallel turns on the same session and across multiple sessions serialize cleanly via per-session `asyncio.Lock` with zero lost messages or SQLite lock errors.

---

## 4. Remaining Risks & Remediation Plan

| Risk | Severity | Current Mitigation | Planned Remediation (Post-Stage 10 / Pre-Release) |
| :--- | :--- | :--- | :--- |
| **Local `.env` permissions (`0644`)** | Medium | `.env` is ignored by Git (`.gitignore`). | Run `chmod 600 .env` on host and enforce a startup permission warning if `.env` is group/world-readable. |
| **Plaintext SQLite DB at rest** | Medium | Local filesystem permissions (`0600` on backups), secret rejection in Memory module, loopback-only default. | Document Fedora LUKS full-disk encryption as baseline; evaluate SQLCipher or OS keyring (`SecretService`) for optional DB encryption. |
| **No TLS termination inside Uvicorn** | Medium (only if LAN enabled) | LAN mode disabled by default and requires strong Bearer token. | Require reverse proxy (Caddy/nginx) with TLS whenever `LEON_ALLOW_LAN=true` is used outside loopback. |
| **No automated CVE scanner in CI yet** | Low-Medium | Current pinned versions audited manually; `pip check` clean. | Add `pip-audit` to `requirements-dev.txt` and GitHub Actions workflow before public release. |
| **Per-IP API rate limiting** | Low (loopback) / Medium (LAN) | Integration-level rate limits and local model concurrency (`1`) are enforced. | Add HTTP-level token-bucket rate limiter to `APIAccessControlMiddleware` before enabling multi-client LAN/Web/Mobile access. |
| **Prompt injection is probabilistic** | Inherent AI Risk | Multi-layer data fences, tag sanitization, tool allowlists, explicit user approval for writes, and agent kill switch. | Continue treating all LLM outputs as untrusted inputs; never auto-approve write/destructive tools. |
