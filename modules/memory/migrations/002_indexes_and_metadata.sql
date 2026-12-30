-- Migration 002: Query indexes and baseline memory metadata entries.

CREATE INDEX IF NOT EXISTS idx_messages_session_id_id
    ON conversation_messages (session_id, id);

CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON conversation_sessions (updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_category_importance
    ON long_term_memories (category, importance DESC, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_source_session
    ON long_term_memories (source_session_id);
