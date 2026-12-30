-- Non-destructive migration for Module 1: Job Offers CRUD
-- Preserves all 849 existing rows in job_offers

ALTER TABLE job_offers
    ADD COLUMN IF NOT EXISTS location TEXT,
    ADD COLUMN IF NOT EXISTS contract_type TEXT,
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'published',
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'job_offers_status_check'
    ) THEN
        ALTER TABLE job_offers
            ADD CONSTRAINT job_offers_status_check
            CHECK (status IN ('published', 'closed', 'archived'));
    END IF;
END $$;

CREATE SEQUENCE IF NOT EXISTS job_offers_id_seq START WITH 850;

SELECT setval(
    'job_offers_id_seq',
    GREATEST(
        COALESCE(
            (SELECT MAX(NULLIF(regexp_replace(job_id, '\D', '', 'g'), '')::BIGINT) FROM job_offers),
            0
        ),
        849
    )
);
