# LEON Core REST API Reference (v1.0.0)

Base URL (default loopback): `http://127.0.0.1:8000`  
Interactive OpenAPI docs when running: `http://127.0.0.1:8000/docs`

## Authentication & Security Headers

- **Default mode:** Loopback clients only (`127.0.0.1` / `::1`); remote LAN requests receive `403`.
- **Authenticated mode (`LEON_API_TOKEN` set, mandatory when `LEON_ALLOW_LAN=true`):** Pass `Authorization: Bearer <token>` or `X-LEON-API-Key: <token>` on all `/api/v1/*` routes (`401` on invalid/missing token).
- **Body Size Limit:** Enforced globally (`LEON_MAX_REQUEST_MB`, default `16 MB` -> `413`).

## 1. Core, Health & Models

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service name, version (`1.0.0`), status |
| `GET` | `/health` | Core status, active provider/model readiness, memory DB status |
| `GET` | `/api/v1/models` | Active route and configured providers/models |
| `PUT` | `/api/v1/models/active` | Switch active model/provider (`{"model": "...", "provider": null}`) |
| `GET` | `/api/v1/models/runtime` | Live RAM/VRAM snapshot, active route resource assessment, running Ollama models (`/api/ps`), and model profiles |
| `POST` | `/api/v1/models/unload` | Unload local GPU-resident model(s) immediately (`keep_alive: 0`) to reclaim VRAM |

## 2. Conversation & Languages

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/sessions` | List persistent conversation sessions |
| `POST` | `/api/v1/sessions` | Create session (`{"language": "auto"}`) -> `201` |
| `GET` | `/api/v1/sessions/{session_id}/messages` | Get persisted message history for a session |
| `DELETE` | `/api/v1/sessions/{session_id}` | Delete session and its history |
| `POST` | `/api/v1/chat` | Multi-turn chat (`message`, optional `session_id`, `language`, `model`, `provider`) |
| `GET` | `/api/v1/languages` | Supported (`ru/kk/en/ko/zh`) and planned (`uz`) languages |
| `GET` / `PUT` | `/api/v1/preferences/language` | Get or lock global user language preference |
| `GET` / `PUT` | `/api/v1/sessions/{session_id}/language` | Get or lock session language (`auto` or ISO code) |

## 3. Persistent Memory

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/memory/stats` | Session, message, preference, and long-term memory counts |
| `GET` / `PUT` | `/api/v1/memory/consent` | Get or update user memory consent flags |
| `GET` | `/api/v1/memory/entries` | List or search long-term memories (`?q=&category=&limit=`) |
| `POST` | `/api/v1/memory/entries` | Add confirmed memory (`403` if consent disabled, `422` if secret detected) |
| `PUT` | `/api/v1/memory/entries/{memory_id}` | Update a long-term memory |
| `DELETE` | `/api/v1/memory/entries/{memory_id}` | Delete a long-term memory |

## 4. Knowledge Base & RAG

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/knowledge/documents` | List indexed PDF/TXT/MD documents |
| `POST` | `/api/v1/knowledge/documents` | Index document by `file_path` (guarded by `SafeLocalFileGuard`) -> `201` |
| `POST` | `/api/v1/knowledge/documents/{doc_id}/reindex` | Re-index an existing document |
| `DELETE` | `/api/v1/knowledge/documents/{doc_id}` | Remove document and chunks from index |
| `POST` | `/api/v1/knowledge/search` | Semantic search returning scored fragments with source metadata |
| `POST` | `/api/v1/knowledge/ask` | Grounded RAG answer with verified source & page citations |

## 5. Autonomous Agents & Kill Switch

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/agents` | List agents (`research`, `coding`, `file`, `system`) and whitelisted tools |
| `GET` | `/api/v1/agents/status` | Agent kill-switch state, task count, pending approvals count |
| `POST` | `/api/v1/agents/disable` | Emergency kill switch: cancel active tasks, clear approvals, block execution |
| `POST` | `/api/v1/agents/enable` | Re-enable agent execution |
| `GET` | `/api/v1/agents/tasks` | List agent tasks |
| `POST` | `/api/v1/agents/tasks` | Start task (`goal`, optional `agent_name`, `steps`) -> `201` |
| `GET` | `/api/v1/agents/tasks/{task_id}` | Get task state, step details, and execution audit history |
| `POST` | `/api/v1/agents/tasks/{task_id}/cancel` | Cancel pending/running/awaiting task |
| `GET` | `/api/v1/agents/approvals` | List pending write-action confirmation requests |
| `POST` | `/api/v1/agents/approvals/{approval_id}/approve` | Approve write action and resume task |
| `POST` | `/api/v1/agents/approvals/{approval_id}/deny` | Deny write action and terminate task safely |

## 6. Speech System

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/speech/status` | Audio I/O, STT, TTS, wake words, and RAM/VRAM snapshot |
| `POST` | `/api/v1/speech/sessions` | Create voice session -> `201` |
| `POST` | `/api/v1/speech/sessions/{id}/turn` | Process base64 WAV turn |
| `POST` | `/api/v1/speech/sessions/{id}/listen` | Record from microphone, transcribe, reply, and play audio |
| `POST` | `/api/v1/speech/sessions/{id}/stop` | Interrupt/stop active playback |
| `POST` | `/api/v1/speech/sessions/{id}/restart` | Reset voice session cleanly after error |
| `DELETE` | `/api/v1/speech/sessions/{id}` | Delete voice session |
| `POST` | `/api/v1/speech/synthesize` | Synthesize text to base64 WAV (`espeak-ng`/`piper`) |

## 7. Vision & Integrations

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/vision/status` | Vision provider readiness, limits, and camera policy (`camera_streams_enabled: false`) |
| `POST` | `/api/v1/vision/analyze` | Analyze PNG/JPEG/WEBP (`file_path` or `image_base64`) -> metadata, features, description, context |
| `POST` | `/api/v1/vision/chat` | Analyze image and inject sanitized visual context into a conversation turn |
| `GET` | `/api/v1/integrations` | List registered integrations with public permission & limit summaries (no secrets) |
| `GET` | `/api/v1/integrations/health` | Run health checks across registered integrations |
| `POST` | `/api/v1/integrations/{id}/execute` | Execute a permitted operation (`operation`, `payload`, `is_write`, `approved`) |

## 8. System Integrity, Backup & Recovery

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/system/integrity` | Run `PRAGMA integrity_check` on Memory and Knowledge SQLite DBs |
| `GET` | `/api/v1/system/backups` | List backup manifests |
| `POST` | `/api/v1/system/backups` | Create verified online SQLite backup (`{"label": "..."}`) -> `201` |
| `POST` | `/api/v1/system/backups/{backup_id}/verify` | Verify SHA-256 checksums and SQLite integrity |
| `POST` | `/api/v1/system/backups/{backup_id}/restore` | Verify, quarantine live DBs, atomically restore, and reinitialize services |

## Standard Error Status Codes

- `400` Bad request / invalid provider or model
- `401` Missing or invalid API token
- `403` Forbidden action, denied permission, LAN disabled, or sensitive path blocked
- `404` Session, document, task, approval, integration, or backup not found
- `409` Duplicate document or corrupted source DB during backup
- `413` Request body or image size exceeds limit
- `415` Unsupported file/image format
- `422` Validation error, corrupted image/PDF, secret detected, or tampered backup
- `429` Integration rate or concurrency limit exceeded
- `502` Model or upstream integration returned invalid response / error
- `503` Service unavailable (DB offline, vision/RAM limit, disabled agent kill switch or integration)
- `504` Model or integration request timed out
