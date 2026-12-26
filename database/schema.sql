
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
    description_length INTEGER NOT NULL
);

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
