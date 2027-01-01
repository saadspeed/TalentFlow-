
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    resume_text TEXT NOT NULL,
    category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_offers (
    job_id TEXT PRIMARY KEY,
    job_title TEXT NOT NULL,
    job_description TEXT NOT NULL,
    company_name TEXT NOT NULL,
    description_length INTEGER NOT NULL,
    location TEXT,
    contract_type TEXT,
    status TEXT NOT NULL DEFAULT 'published' CHECK (status IN ('published', 'closed', 'archived')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE SEQUENCE IF NOT EXISTS job_offers_id_seq START WITH 1;

CREATE TABLE IF NOT EXISTS occupations (
    occupation_id TEXT PRIMARY KEY,
    concept_uri TEXT NOT NULL,
    isco_group INTEGER NOT NULL,
    code TEXT NOT NULL,
    preferred_label TEXT NOT NULL,
    alternative_labels TEXT NOT NULL,
    status TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id TEXT PRIMARY KEY,
    concept_uri TEXT NOT NULL,
    preferred_label TEXT NOT NULL,
    alternative_labels TEXT,
    skill_type TEXT,
    reuse_level TEXT,
    status TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS occupation_skills (
    occupation_id TEXT NOT NULL REFERENCES occupations(occupation_id),
    skill_id TEXT NOT NULL REFERENCES skills(skill_id),
    occupation_uri TEXT NOT NULL,
    occupation_label TEXT NOT NULL,
    skill_uri TEXT NOT NULL,
    skill_label TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    skill_type TEXT,
    PRIMARY KEY (occupation_id, skill_id, relation_type)
);

CREATE TABLE IF NOT EXISTS skill_taxonomy (
    skill_id TEXT PRIMARY KEY REFERENCES skills(skill_id),
    preferred_label TEXT NOT NULL,
    alternative_labels TEXT,
    skill_group TEXT,
    source TEXT NOT NULL
);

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
