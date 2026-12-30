# LEON — Installation & Launch Guide (Fedora 45 GNOME Wayland)

## 1. Prerequisites

- **OS:** Fedora 45 (GNOME Wayland)
- **Python:** Python 3.13 (`python3.13` — note that Fedora 45 system `/usr/bin/python3` may be Python 3.15; always build `.venv` with `python3.13`)
- **Ollama:** Installed and running locally on `http://127.0.0.1:11434` with `qwen3:8b`
- **Audio (for Speech TTS/Capture):** PipeWire (`pw-record`, `pw-play`) and `espeak-ng` (installed on Fedora 45)
- **Recommended Hardware:** 16 GB RAM, NVIDIA GPU with >= 6 GB VRAM (e.g., RTX 4050 Laptop)

## 2. Environment Setup

```bash
cd ~/LEON

# Create isolated Python 3.13 virtualenv
python3.13 -m venv .venv
source .venv/bin/activate

# Install Core, Desktop (PySide6 Wayland), and Dev/Test dependencies
pip install -r requirements.txt -r requirements-desktop.txt -r requirements-dev.txt

# Verify dependency consistency
pip check
```

## 3. Configuration

```bash
cp .env.example .env
chmod 600 .env
```

Key settings in `.env`:
- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `OLLAMA_MODEL=qwen3:8b`
- `LEON_MEMORY_DB_PATH=data/leon_memory.db`
- `LEON_KNOWLEDGE_DB_PATH=data/leon_knowledge.db`
- `LEON_BACKUP_DIR=data/backups`
- `LEON_API_HOST=127.0.0.1`
- `LEON_ALLOW_LAN=false` (keep `false` for local desktop use)
- `LEON_MAX_REQUEST_MB=16`

### Optional: Enabling Authenticated LAN Access

LEON refuses non-loopback binding unless both LAN opt-in and a strong API token (>= 16 chars) are set:

```bash
LEON_API_HOST=0.0.0.0
LEON_ALLOW_LAN=true
LEON_API_TOKEN=<generate-at-least-32-random-characters>
```

> Always place a TLS reverse proxy (Caddy/nginx) in front of LEON when enabling LAN access.

## 4. Verify Ollama & Qwen 3 8B

```bash
ollama --version
ollama list
# Pull if not present:
# ollama pull qwen3:8b
```

## 5. Launching LEON

### Terminal 1 — LEON Core API

```bash
cd ~/LEON
.venv/bin/uvicorn core.orchestrator.main:app --host 127.0.0.1 --port 8000
```

Verify health:

```bash
curl -s http://127.0.0.1:8000/health
```

### Terminal 2 — LEON Desktop Application (GNOME Wayland)

```bash
cd ~/LEON
.venv/bin/python -m apps.desktop.main
# Or via launcher script:
.venv/bin/python scripts/run_desktop.py
```

Desktop UI preferences (theme, window size, last session ID) are stored separately at `~/.config/leon/desktop_settings.json`.

## 6. Optional Speech STT Engine (`faster-whisper`)

Real local TTS (`espeak-ng`) works immediately for `ru`, `kk`, `en`, `ko`, `zh`. To enable live microphone speech-to-text locally (CPU `int8` recommended while Qwen3 8B uses GPU VRAM):

```bash
.venv/bin/pip install faster-whisper
```

## 7. Running Tests

```bash
# Full automated test suite (headless Qt offscreen)
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v

# Live Ollama + Qwen 3 8B integration check
LEON_RUN_INTEGRATION=1 QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v tests/integration/test_ollama_integration.py
```
