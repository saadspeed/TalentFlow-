-- TalentFlow AI — C5 Phase 6 Reversible Migration (UP)
-- Adds isolated, TTL-governed conversational session tables for Module 7.
-- Does NOT modify any existing tables in database/schema.sql.

CREATE TABLE IF NOT EXISTS assistant_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    active_candidate_id TEXT,
    active_job_id TEXT,
    context_summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant_messages (
    message_id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES assistant_sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_assistant_sessions_user_updated
    ON assistant_sessions (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_assistant_sessions_expires
    ON assistant_sessions (expires_at);

CREATE INDEX IF NOT EXISTS idx_assistant_messages_session_id
    ON assistant_messages (session_id, message_id DESC);
