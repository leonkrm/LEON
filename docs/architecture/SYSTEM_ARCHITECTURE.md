# LEON System Architecture (Release 1.0)

## 1. Architectural Style

LEON follows a **modular monolith with strict layer boundaries**:

- **Modular Orchestrator (`core/orchestrator/`)** separates thin app assembly (`main.py`, `create_app()`), service composition & `lifespan` (`lifespan.py`), FastAPI DI providers (`dependencies.py`), shared conversation turn execution (`chat_service.py`), serializers (`serializers.py`), grouped Pydantic schemas (`schemas/`), and 10 domain `APIRouter` modules (`routers/`). Business logic stays in services/modules rather than route handlers.
- **Independent Domain Modules (`modules/*`)** own their own contracts, storage, resource guards, and error hierarchies with minimal cross-coupling.
- **Thin Presentation Clients (`apps/desktop/`)** contain zero AI, memory, RAG, agent, or routing logic and interact with LEON Core strictly over HTTP/JSON.

```mermaid
flowchart LR
    Desktop["LEON Desktop (PySide6 / Wayland)"] -->|HTTP JSON| MW["ASGI Security Layer (Access Control + Size Limit)"]
    MW --> Core["FastAPI Orchestrator (core/orchestrator)"]

    Core --> Conv["Conversation Manager"]
    Core --> Lang["Multilingual System (ru/kk/en/ko/zh)"]
    Core --> Router["Hybrid Model Router"]
    Core --> Mem["Persistent Memory (SQLite)"]
    Core --> KB["Knowledge Base & RAG (SQLite)"]
    Core --> Agent["Agent Orchestrator & Kill Switch"]
    Core --> Speech["Speech System (PipeWire / STT / TTS)"]
    Core --> Vision["Vision Service & CV Contracts"]
    Core --> Int["Integrations Manager"]
    Core --> Backup["SQLite Backup & Recovery"]

    Router --> Ollama["Local Ollama (qwen3:8b)"]
    Router -.-> Cloud["Optional Cloud Providers (disabled by default)"]
    Vision --> OllamaV["Ollama Multimodal Vision API"]
```

## 2. Directory & Responsibility Map

| Path | Responsibility | Independence Guarantees |
| :--- | :--- | :--- |
| `core/config.py` | Validated `.env` settings & LAN security invariants | Fails fast on invalid config or unprotected LAN binding |
| `core/hardware.py` | Canonical Linux `/proc/meminfo` & `nvidia-smi` RAM/VRAM snapshot probing | Shared by Core, Knowledge, Speech, Agent tools, and injected into VisionResourceGuard |
| `core/orchestrator/` | Modular FastAPI composition (`main.py`, `lifespan.py`, `dependencies.py`, `chat_service.py`, `serializers.py`, `schemas/`, `routers/`) | 10 domain `APIRouter` modules exposing all 57 API endpoints (+ 4 built-in FastAPI docs routes = 61 total) with full backward compatibility |
| `core/security/` | Access control middleware, body size limits, log secret redaction, `SafeLocalFileGuard`, prompt injection guard | Applied globally across Core API |
| `core/reliability/` | Online SQLite backup, SHA-256 verification, quarantine & atomic recovery | Protects Memory & Knowledge DBs |
| `core/conversation/` | Session lifecycle, system prompt, per-session `asyncio.Lock`, context window trimming | Works with or without Persistent Memory |
| `core/model_router/` | `AIProvider` contract, `OllamaProvider`, cloud base, routing & fallback | Orchestrator is provider-agnostic |
| `core/language/` | `lingua` + script/code-switch detector, preference resolution, model instructions | Isolated from prompt-only hacks |
| `modules/memory/` | SQLite repository + migrations, consent rules, secret detection/redaction | Repository interface allows future PostgreSQL migration |
| `modules/knowledge/` | PDF/TXT/MD loaders, chunker, embeddings, SQLite vector store, RAG & source citations | Independent from Conversation & Memory |
| `modules/agent/` | Research/Coding/File/System agents, tool registry, `WorkspaceGuard`, approvals, kill switch | Zero arbitrary shell; write actions require explicit confirmation |
| `modules/speech/` | PipeWire audio I/O, STT (`faster-whisper`), TTS (`espeak-ng`/`piper`), wake word «Леон» | Hardware memory guard respects 6 GB VRAM |
| `modules/vision/` | PNG/JPEG/WEBP validator, local 0-VRAM features, `OllamaVisionProvider`, future CV/Camera contracts | Zero imports from Core/Memory/Agent/`LEON-STORE-AI`; cameras default-deny |
| `modules/integrations/` | Unified `Integration` interface (`api`, `external_service`, `local_app`, `device`), rate/concurrency/permission guard | Default-deny for network, write, and device scopes |
| `apps/desktop/` | PySide6 Wayland Desktop UI (`Home`, `Chat`, `Knowledge`, `Agents`, `Memory`, `Settings`) | Verified by AST test to have zero imports from `core/` or `modules/` |

## 3. Hardware Envelope (Target Machine)

- **OS:** Fedora 45 GNOME Wayland
- **CPU / RAM / GPU:** Intel Core i7-12700H · 16 GB RAM · NVIDIA RTX 4050 Laptop (6 GB VRAM)
- **Resource Policies:**
  - `qwen3:8b` (`Q4_K_M`) occupies ~5.2 GB VRAM -> `max_concurrent_local_models: 1`, `max_concurrent_local_requests: 1`.
  - Knowledge embeddings, local visual features, and `espeak-ng` TTS run at 0 MB VRAM on CPU.
  - `SpeechMemoryGuard` and `VisionResourceGuard` check live RAM/VRAM before authorizing GPU workloads.

## 4. Defense-in-Depth Security Boundaries

1. **Network boundary:** Loopback-only (`127.0.0.1`) by default; LAN exposure requires explicit `LEON_ALLOW_LAN=true` + strong `LEON_API_TOKEN` (>= 16 chars).
2. **Payload boundary:** `RequestSizeLimitMiddleware` caps HTTP request bodies (default 16 MB).
3. **Filesystem boundary:** `SafeLocalFileGuard` blocks OS/credential paths and symlink escapes on Knowledge/Vision ingestion; `WorkspaceGuard` confines Agent file tools.
4. **Secret boundary:** `SecretRedactingFilter` scrubs logs; `modules/memory/security.py` blocks plaintext secrets in DB; all external API keys come solely from environment variables.
5. **Untrusted data boundary:** Document excerpts, tool outputs, OCR text, and external API payloads are fenced and sanitized against prompt injection.
6. **External separation:** `LEON-STORE-AI` remains a completely separate project with zero shared runtime state or imported code.
