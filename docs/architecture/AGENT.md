# LEON Agent & Tools System Architecture (Stage 6)

## Overview

`modules/agent/` implements a security-first, extensible autonomous agent framework allowing LEON to plan and execute whitelisted multi-step actions safely without arbitrary shell access or uncontrolled filesystem mutations.

## Core Components

1. **Agent Orchestrator** (`modules/agent/orchestrator.py`) — coordinates planning, step execution, pause/resume on approval gates, fallback recovery, and cancellation.
2. **Task Planner** (`modules/agent/agents.py`) — routes goals to specialized agents, blocks forbidden intents upfront, and validates multi-step plans.
3. **Tool Registry** (`modules/agent/registry.py`) — central typed allowlist (`Pydantic` `extra="forbid"` schemas); permanently blocks forbidden tool names (`shell`, `bash`, `delete_file`, `git_push`, `install_package`, etc.).
4. **Tool Executor & Error Recovery** (`modules/agent/executor.py`) — isolated async/thread execution, strict timeouts, bounded retries for transient errors, and optional step fallbacks.
5. **Permission Manager** (`modules/agent/permissions.py`) — enforces per-agent allowlists, read-only vs write separation, and explicit user confirmation (`AWAITING_APPROVAL` -> `approve_and_resume` / `deny_approval`).
6. **Execution History** (`modules/agent/history.py`) — thread-safe audit log (`ExecutionRecord`) and structured logging.
7. **Task State Manager** (`modules/agent/state.py`) — lifecycle states (`pending`, `running`, `awaiting_approval`, `completed`, `failed`, `denied`, `cancelled`) and cooperative cancellation (`asyncio.Event`).
8. **Security Guard** (`modules/agent/security.py`) — `WorkspaceGuard` sandbox (blocks path traversal, symlink escapes, home/system paths, `.git/`, `.env`, `secrets/`, `*.key`, `*.pem`) and prompt-injection detection/sanitization for untrusted tool outputs.

## Specialized Agents

- **Research Agent (`research`)** — read-only search, source comparison, and grounded Markdown report generation over LEON's local Knowledge Base.
- **Coding Agent (`coding`)** — project structure inspection, static AST syntax checks (no code execution), code search, fix proposals, and confirmation-gated unit test creation strictly under `tests/`.
- **File Agent (`file`)** — sandboxed file search/read plus confirmation-gated file creation and targeted editing (no file deletion capability).
- **System Agent (`system`)** — read-only OS/RAM/disk info, LEON internal service health, and strictly allowlisted read-only diagnostic commands (`shell=False`, fixed `argv`).
