-- Non-destructive migration for Module 6: LLM Interview Generation
-- Preserves all existing candidates, job_offers, and applications

CREATE SEQUENCE IF NOT EXISTS generated_interviews_id_seq START WITH 1;

CREATE TABLE IF NOT EXISTS generated_interviews (
    interview_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES job_offers(job_id),
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    interview_type TEXT NOT NULL CHECK (interview_type IN ('hr', 'technical', 'mixed')),
    language TEXT NOT NULL CHECK (language IN ('fr', 'en')),
    question_count INTEGER NOT NULL CHECK (question_count IN (5, 10, 15)),
    questions_json JSONB NOT NULL,
    model_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_interviews_job_id ON generated_interviews(job_id);
CREATE INDEX IF NOT EXISTS idx_interviews_candidate_id ON generated_interviews(candidate_id);
CREATE INDEX IF NOT EXISTS idx_interviews_created_at ON generated_interviews(created_at DESC);
