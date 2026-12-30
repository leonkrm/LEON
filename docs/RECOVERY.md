# LEON — Backup, Recovery & Incident Runbook

## 1. Creating Verified Backups

LEON provides consistent online SQLite backups (`sqlite3.Connection.backup()`) with SHA-256 checksums and `PRAGMA integrity_check` verification for both `leon_memory.db` and `leon_knowledge.db`.

### Via Core API (Recommended)

```bash
# Create labeled backup (returns backup_id and file checksums)
curl -X POST http://127.0.0.1:8000/api/v1/system/backups \
  -H "Content-Type: application/json" \
  -d '{"label": "daily"}'

# List available backups
curl http://127.0.0.1:8000/api/v1/system/backups

# Verify checksums and SQLite integrity of a backup
curl -X POST http://127.0.0.1:8000/api/v1/system/backups/<BACKUP_ID>/verify
```

Backups are saved under `LEON_BACKUP_DIR` (`data/backups/<BACKUP_ID>/`) with `0700` directory permissions and `0600` database file permissions.

## 2. Detecting Database Corruption

```bash
curl http://127.0.0.1:8000/api/v1/system/integrity
```

- Returns `"healthy": true` when both Memory and Knowledge DBs pass `PRAGMA integrity_check`.
- If a database is corrupted, LEON refuses to overwrite backups with corrupted data (`HTTP 409`).

## 3. Restoring from Backup

### Option A — Online Restore via API (when LEON Core is running)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/system/backups/<BACKUP_ID>/restore
```

What LEON does automatically:
1. Verifies the target backup's SHA-256 checksums and SQLite integrity BEFORE touching live data (tampered backups are rejected with `HTTP 422`).
2. Safely closes active `MemoryService` and `KnowledgeService` connections.
3. Quarantines existing/corrupted DB files as `*.pre_restore_<UTC_TIMESTAMP>.bak`.
4. Deletes stale `-wal` and `-shm` sidecar files.
5. Atomically swaps verified backup copies into place (`os.replace`) with `0600` permissions.
6. Re-initializes Memory, Knowledge, Conversation, Language, and Agent services cleanly.

### Option B — Offline CLI Restore (if LEON Core fails to start due to DB corruption)

```bash
cd ~/LEON
.venv/bin/python -c "
from core.config import load_settings
from core.reliability import DatabaseBackupManager

s = load_settings()
mgr = DatabaseBackupManager(s.resolved_backup_dir_path)
backups = mgr.list_backups()
print('Latest backup:', backups[0].backup_id)
print(mgr.restore_backup(
    backups[0].backup_id,
    {
        'memory': s.resolved_memory_db_path,
        'knowledge': s.resolved_knowledge_db_path,
    },
))
"
```

Then restart LEON Core (`uvicorn core.orchestrator.main:app --host 127.0.0.1 --port 8000`).

## 4. Emergency Agent Kill Switch

If an autonomous agent behaves unexpectedly or maintenance is needed:

```bash
# Immediately disable agents, cancel active/pending tasks, and deny pending approvals
curl -X POST http://127.0.0.1:8000/api/v1/agents/disable \
  -H "Content-Type: application/json" \
  -d '{"reason": "Operator emergency stop"}'

# Check agent status
curl http://127.0.0.1:8000/api/v1/agents/status

# Re-enable explicitly when ready
curl -X POST http://127.0.0.1:8000/api/v1/agents/enable
```

## 5. Ollama Outage & Recovery

- If Ollama stops or restarts, `GET /health` reports `"provider_status": "unavailable"` and `POST /api/v1/chat` returns `HTTP 502` (or `504` on timeout) without corrupting session history.
- Restart Ollama (`systemctl restart ollama` or `ollama serve`) — LEON automatically reconnects on the next request without restarting LEON Core or losing chat sessions.
