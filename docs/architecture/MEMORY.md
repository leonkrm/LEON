# LEON Persistent Memory Architecture (Stage 2)

## Overview

`modules/memory/` implements an independent, framework-agnostic Persistent Memory subsystem for LEON. It contains zero FastAPI coupling and separates storage access behind a `MemoryRepository` protocol so SQLite can later be replaced by PostgreSQL without changing core business logic or API layers.

## Layered Structure

- `modules/memory/models.py` — immutable domain records across four memory layers:
  1. **Conversation History** (`SessionRecord`, `MessageRecord`)
  2. **User Preferences** (`UserPreference`, `MemoryConsentSettings`)
  3. **Long-term Memory** (`MemoryEntry`, `MemoryCandidate`)
  4. **Memory Metadata** (`MemoryMetadataRecord`, `MemoryStats`)
- `modules/memory/repository.py` — storage-agnostic `MemoryRepository` protocol.
- `modules/memory/migrations/` & `modules/memory/migrations.py` — transactional, idempotent, versioned SQL migrations (`schema_migrations`).
- `modules/memory/sqlite_repository.py` — thread-safe SQLite backend (`WAL`, foreign keys, `PRAGMA quick_check`, Unicode case-insensitive search).
- `modules/memory/security.py` — plaintext secret detection/rejection (`SecretDetectedError`) for preferences, metadata, and long-term memories, plus redaction (`[REDACTED_SECRET]`) for conversation history.
- `modules/memory/selector.py` — deterministic `MemorySelector` producing high-signal candidates without auto-saving.
- `modules/memory/service.py` — `MemoryService` enforcing validation, consent controls, context-window trimming (`max_context_messages` + `max_context_chars`), CRUD, and search.

## User Control & Consent

Ordinary chat messages are **never** automatically written to `long_term_memories`.
Default consent flags (stored in `user_preferences`):
- `memory.consent.allow_long_term_memory = true` (can be disabled to block all long-term writes)
- `memory.consent.allow_auto_extraction = false`
- `memory.consent.require_explicit_confirmation = true`

Automatic saving from `evaluate_message_for_long_term_memory()` occurs only when the user explicitly opts in (`allow_long_term_memory=True`, `allow_auto_extraction=True`, `require_explicit_confirmation=False`).

## PostgreSQL Migration Readiness

- All domain interfaces use standard Python types and UTC ISO-8601 timestamps.
- Tables are normalized with explicit primary keys and foreign keys (`ON DELETE CASCADE` for session messages, `ON DELETE SET NULL` for `long_term_memories.source_session_id`).
- Switching storage requires implementing `MemoryRepository` for PostgreSQL and wiring it in application composition (`core/orchestrator/main.py`).
