# ADR-0001: Hybrid Model Router Architecture

**Date:** 2026-12-30  
**Status:** Accepted (Stage 3)

## Context

LEON initially coupled `ModelRouter` and `core/orchestrator/main.py` directly to `OllamaClient` and `OllamaError`. As LEON grows into a local-first hybrid platform, it needs to:

1. Support multiple local models and future cloud providers behind one uniform contract.
2. Keep the FastAPI Orchestrator completely agnostic of Ollama or specific cloud APIs.
3. Respect the target hardware envelope: Intel Core i7-12700H, RTX 4050 Laptop (**6 GB VRAM**), **16 GB RAM**, with `qwen3:8b` (`Q4_K_M`, ~5.2 GB) as the primary local model.
4. Keep cloud API secrets strictly outside source code and prevent accidental paid API calls.

## Decision

1. **Unified `AIProvider` Protocol (`core/model_router/provider.py`):**
   Every provider implements `generate()`, `stream()`, `health()`, `model_available()`, `list_models()`, and `aclose()`, returning normalized `ModelResponse` / `ModelStreamChunk` objects and raising normalized `ModelRouterError` subclasses.
2. **Hardware-Aware Local Execution (`OllamaProvider`):**
   - Local GPU requests are bounded by `asyncio.Semaphore(max_concurrent_requests)` (default `1`) to avoid VRAM thrashing on 6 GB GPUs.
   - `OllamaProvider` never assumes multiple large models can be loaded concurrently in VRAM and supports explicit `keep_alive` control.
3. **Cloud Provider Architecture (`CloudProviderBase` + `OpenAICompatibleProvider`):**
   - Cloud providers are declared in `configs/models.yaml` with `enabled: false` by default.
   - Secrets are resolved strictly from environment variable names (`api_key_env`) via `resolve_api_key()`.
   - `fallback_chain` defaults to empty (`[]`) so LEON never silently falls back to paid cloud APIs without explicit user opt-in.
4. **Provider-Agnostic Orchestrator:**
   - `core/orchestrator/main.py` depends exclusively on `ModelRouter`, `ModelResponse`, `RouterHealth`, and `ModelRouterError`.

## Consequences

- Existing Ollama + Qwen 3 8B behavior continues working out of the box.
- Adding a new local or cloud provider requires implementing `AIProvider` and registering a provider entry in `configs/models.yaml` without touching Orchestrator or Conversation Manager.
- Streaming is built into the provider and router contract without breaking synchronous JSON chat responses.
