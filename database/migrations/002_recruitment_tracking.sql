-- Non-destructive migration for Module 8: Recruitment Tracking Pipeline
-- Preserves all existing candidates (2647) and job_offers (849+)

CREATE SEQUENCE IF NOT EXISTS applications_id_seq START WITH 1;

CREATE TABLE IF NOT EXISTS applications (
    application_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    job_id TEXT NOT NULL REFERENCES job_offers(job_id),
    stage TEXT NOT NULL DEFAULT 'received' CHECK (
        stage IN ('received', 'prescreening', 'hr_interview', 'tech_interview', 'decision')
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT applications_candidate_job_unique UNIQUE (candidate_id, job_id)
);

CREATE TABLE IF NOT EXISTS application_stage_history (
    history_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES applications(application_id) ON DELETE CASCADE,
    previous_stage TEXT CHECK (
        previous_stage IS NULL OR previous_stage IN ('received', 'prescreening', 'hr_interview', 'tech_interview', 'decision')
    ),
    new_stage TEXT NOT NULL CHECK (
        new_stage IN ('received', 'prescreening', 'hr_interview', 'tech_interview', 'decision')
    ),
    changed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_applications_job_id ON applications(job_id);
CREATE INDEX IF NOT EXISTS idx_applications_candidate_id ON applications(candidate_id);
CREATE INDEX IF NOT EXISTS idx_applications_stage ON applications(stage);
CREATE INDEX IF NOT EXISTS idx_app_history_app_id ON application_stage_history(application_id, changed_at ASC);
