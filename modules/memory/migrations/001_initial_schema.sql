-- Migration 001: Initial schema for LEON Persistent Memory.
-- Uses portable relational layout compatible with SQLite and future PostgreSQL migration.

CREATE TABLE IF NOT EXISTS conversation_sessions (
    session_id TEXT PRIMARY KEY,
    language TEXT NOT NULL DEFAULT 'auto',
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id)
        REFERENCES conversation_sessions(session_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_preferences (
    pref_key TEXT PRIMARY KEY,
    pref_value TEXT NOT NULL,
    value_type TEXT NOT NULL DEFAULT 'str',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS long_term_memories (
    memory_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
    source_session_id TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    is_confirmed INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (source_session_id)
        REFERENCES conversation_sessions(session_id)
        ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS memory_metadata (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
