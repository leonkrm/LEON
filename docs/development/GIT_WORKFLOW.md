# LEON — Git & Release Workflow

This document defines the version-control, security hygiene, commit, and release standards for the LEON repository (`https://github.com/leonkrm/LEON.git`).

---

## 1. Branching Strategy

- **`main`** — Always releasable, verified baseline. Every commit on `main` must pass `py_compile`, `pip check`, and the full automated test suite.
- **Feature / Phase branches** — For ongoing phases (Phase 3+), create short-lived descriptive branches off `main`:
  - `feat/<scope>-<short-name>` (e.g., `feat/desktop-async-workers`, `feat/core-streaming-sse`)
  - `refactor/<scope>-<short-name>` (e.g., `refactor/orchestrator-routers`)
  - `fix/<scope>-<short-name>` (e.g., `fix/sqlite-wal-permissions`)
  - `docs/<short-name>` (e.g., `docs/phase-2-release-workflow`)
  - `research/model-lab-<component>` (e.g., `research/model-lab-preprocessing`)
- Avoid force-pushes (`git push --force`), history rewrites on `main`, `git reset --hard`, or `git clean` on unbacked work.

---

## 2. Never-Commit Policy (Strict Exclusions)

The following MUST NEVER be staged or committed to Git (enforced via `.gitignore` and mandatory pre-commit inspection):

- Environment files with live values: `.env`, `.env.*` (only `.env.example` is tracked)
- Credentials and keys: `secrets/`, `*.key`, `*.pem`, `*.p12`, `*.pfx`, `*.kdbx`, hardcoded tokens (`sk-`, `ghp_`, `AKIA`, `AIza`, `Bearer ...`)
- Local databases and user data: `data/`, `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite`, `*.sqlite3`
- Model weights and private datasets: `*.gguf`, `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `models/weights/`, `datasets/private/`
- Backups, caches, logs, and editor state: `*.bak`, `*.orig`, `*.tmp`, `*.log`, `logs/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.vscode/`, `.coverage`

---

## 3. Safe Staging & Pre-Commit Checklist

**Never run `git add .` blindly.** Always stage explicit paths or directories and inspect `git status` and `git diff --cached` before committing.

### Mandatory Pre-Commit Verification

```bash
# 1. Inspect exact staged files
git status -sb
git diff --cached --stat

# 2. Confirm zero ignored sensitive files slipped in
git diff --cached --name-only | grep -E '(^\.env$|\.db($|-)|\.bak$|\.key$|\.pem$|^data/|^secrets/)' && echo "STOP: SENSITIVE FILE STAGED" || echo "STAGED_PATHS_OK"

# 3. Verify compilation, dependencies, and full offline tests
.venv/bin/pip check
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v
```

---

## 4. Commit Message Convention

Use **Conventional Commits**:

```text
<type>(<scope>): <concise summary>

<optional body explaining why and key architectural/security impacts>
```

Allowed types: `feat`, `fix`, `refactor`, `security`, `perf`, `test`, `docs`, `chore`, `release`.

---

## 5. Versioning & Release Process

LEON uses **Semantic Versioning (`MAJOR.MINOR.PATCH`)**:
- `v1.0.0` — First integrated, security-hardened local-first release baseline (Stages 0–11 + Phase 1 security hardening).
- `v1.x.0` — Backward-compatible capabilities (e.g., Phase 3 async Desktop, Phase 6 SSE streaming, Phase 8 neural RAG embeddings).
- `v1.x.y` — Bug fixes and security patches.

### Creating a Release (User-Approved Only)
1. Verify all unit, integration, security, reliability, E2E, Model Lab, and live Ollama checks pass.
2. Update `APP_VERSION` (in `core/orchestrator/main.py`) and `docs/releases/RELEASE_NOTES.md`.
3. Stage explicit files (no `git add .`), review `git diff --cached --stat`, and create the commit.
4. Create an annotated tag:
   ```bash
   git tag -a v1.0.0 -m "LEON v1.0.0 — Local-First AI Companion & Autonomous Agent Platform"
   ```
5. Push branch and tag only when explicitly requested:
   ```bash
   git push origin main
   git push origin v1.0.0
   ```

---

## 6. Clean Release Commit Plan for v1.0.0

To keep Git history readable, the initial v1.0.0 baseline may be committed either as:
- **Option A (Recommended — 2 logical commits):**
  1. `release: LEON v1.0.0 — core platform, modules, desktop, security, and tests` (all platform files under `core/`, `modules/`, `apps/`, `configs/`, `scripts/`, `tests/`, `docs/`, root config/requirements).
  2. `feat(model-lab): add independent research harness and Component 1 tokenizer` (`model-lab/` files only, cleanly separating the research track from the v1.0.0 runtime).
- **Option B (Single squashed release commit):** all `6` modified + `191` untracked verified files in one `release: LEON v1.0.0` commit.
