# LEON — Phase 0 Security Audit

**Date:** 2026-12-30  
**Target Host:** Fedora 45 GNOME Wayland (`leonkerim:leonkerim`)  
**Scope:** File permissions, database ownership, secret management, Git hygiene, API exposure, file upload/path safety, agent execution safety, and backup security.

---

## 1. Confirmed Security Findings (Ordered by Severity)

| ID | Severity | Finding | Evidence (Verified in Phase 0) | Target Phase |
| :--- | :---: | :--- | :--- | :---: |
| **SEC-01** | **HIGH** | World-writable `data/` directory (`0777`) and world-readable SQLite databases (`0644`) | `stat` confirmed `777 leonkerim:leonkerim data`, `644` on `data/leon_memory.db` (`+ -wal/-shm`) and `data/leon_knowledge.db` (`+ -wal/-shm`). Root cause: `SQLiteMemoryRepository._connect()` (`modules/memory/sqlite_repository.py:66`) and `SQLiteVectorStore._connect()` (`modules/knowledge/vector_store.py:55`) do not enforce `0700`/`0600`. | **Phase 1** |
| **SEC-02** | **HIGH** | World-readable `.env` file (`0644`) and no startup permission check | `stat` confirmed `644 leonkerim:leonkerim .env`. `core/config.py:130` loads `.env` without warning if group/other bits (`0o077`) are set. | **Phase 1** |
| **SEC-03** | **MEDIUM** | Desktop settings store & backup quarantine do not enforce `0700`/`0600` | `apps/desktop/settings_store.py:63` saves `~/.config/leon/desktop_settings.json` with default umask; `core/reliability/backup.py:292` copies quarantined DB via `shutil.copy2` preserving weak `0644` mode. | **Phase 1** |
| **SEC-04** | **MEDIUM** | Desktop `LeonAPIClient` lacks API token header support | When `LEON_API_TOKEN` is enabled on Core, `apps/desktop/api_client.py` cannot send `Authorization: Bearer` / `X-LEON-API-Key`, pushing users to disable auth. | **Phase 1** |
| **SEC-05** | **MEDIUM** | `/health` exposes provider/model inventory publicly even when `LEON_API_TOKEN` is configured | `APIAccessControlMiddleware.PUBLIC_PATHS` (`core/security/middleware.py:136`) exempts `/health`, which returns full `providers` dictionary without auth. In authenticated/LAN mode, `/health` should return minimal liveness only or require auth for details. | **Phase 1** |
| **SEC-06** | **MEDIUM** | No per-IP HTTP rate limiting on Core API | Integrations enforce per-minute rate limits, but `/api/v1/chat`, `/api/v1/vision/analyze`, and `/api/v1/system/backups` have no HTTP rate limit (important before LAN/Web exposure). | **Phase 1 / 15** |
| **SEC-07** | **MEDIUM** | No automated dependency vulnerability scanning (`pip-audit`) in dev/CI | `pip check` passes, but CVE scanning is manual until CI is added. | **Phase 19** |
| **SEC-08** | **LOW-MED** | SQLite databases unencrypted at rest | Relies on host disk encryption (LUKS) + filesystem permissions (`0600`). Optional encryption/keyring can be evaluated later. | **Phase 18** |
| **SEC-09** | **LOW** | No built-in TLS termination in Uvicorn | Acceptable for loopback (`127.0.0.1`); TLS reverse proxy is mandatory if `LEON_ALLOW_LAN=true`. | **Docs / Phase 15** |

---

## 2. Verified Working Security Controls

- **Git Secret Hygiene:** `0` secrets found across 156 non-test candidate files; `0` sensitive tracked files; `.gitignore` excludes `.env`, `.env.*`, `secrets/`, `data/`, `*.db`, `*.db-wal`, `*.db-shm`, `*.log`, `*.bak`.
- **Network Exposure Guard:** `core/config.py` refuses startup on non-loopback `LEON_API_HOST` unless `LEON_ALLOW_LAN=true` AND `LEON_API_TOKEN` (>= 16 chars) are set; `APIAccessControlMiddleware` blocks non-loopback clients with `403` by default and uses `hmac.compare_digest` for token auth.
- **Request Body Size Guard:** `RequestSizeLimitMiddleware` enforces `LEON_MAX_REQUEST_MB` (default `16 MB`) on both `Content-Length` and streaming body (`413`).
- **Command Execution & Agent Sandbox:** Static scan verified `0` `shell=True`, `eval`, `exec`, `pickle`, or unsafe `yaml.load`. Forbidden tool blocklist, `WorkspaceGuard` sandbox, write confirmation gate, and emergency Kill Switch (`POST /api/v1/agents/disable`) are all tested.
- **File Path & Symlink Protection:** `SafeLocalFileGuard` blocks `/etc`, `/proc`, `/sys`, `/root`, `.ssh`, `.gnupg`, `.env*`, `*.key`, `*.pem`, null bytes, and symlink escapes on Knowledge & Vision `file_path` endpoints (`403`).
- **Logging Redaction:** `SecretRedactingFilter` scrubs API keys, Bearer tokens, JWTs, private keys, passwords, and credential URIs across Python and ASGI loggers.
- **Backup Integrity:** `DatabaseBackupManager` uses online SQLite backup, SHA-256 checksums, `PRAGMA integrity_check`, `0700`/`0600` backup permissions, and tamper rejection (`422`).
- **Camera Default-Deny:** `CameraPermissionPolicy` and `DeviceIntegration` block camera/device access by default (`403`/`503`).
