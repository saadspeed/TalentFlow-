from dotenv import load_dotenv
import csv
import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

load_dotenv(ROOT / ".env")

DATABASE_URL = os.environ["DATABASE_URL"]

DATASETS = [
    (
        "candidates",
        DATA / "resumes/resumes_clean.csv",
        ["candidate_id", "source_id", "source_dataset",
         "resume_text", "category"],
    ),
    (
        "job_offers",
        DATA / "job_descriptions/job_descriptions_clean.csv",
        ["job_id", "job_title", "job_description",
         "company_name", "description_length"],
    ),
    (
        "occupations",
        DATA / "skills/esco_occupations_clean.csv",
        ["occupation_id", "concept_uri", "isco_group", "code",
         "preferred_label", "alternative_labels",
         "status", "description"],
    ),
    (
        "skills",
        DATA / "skills/esco_skills_clean.csv",
        ["skill_id", "concept_uri", "preferred_label",
         "alternative_labels", "skill_type", "reuse_level",
         "status", "description"],
    ),
    (
        "occupation_skills",
        DATA / "skills/esco_relations_clean.csv",
        ["occupation_id", "occupation_uri", "occupation_label",
         "skill_id", "skill_uri", "skill_label",
         "relation_type", "skill_type"],
    ),
    (
        "skill_taxonomy",
        DATA / "skills/skills_taxonomy.csv",
        ["skill_id", "preferred_label", "alternative_labels",
         "skill_group", "source"],
    ),
]


def load_dataset(conn, table, filepath, columns):
    if not filepath.exists():
        raise FileNotFoundError(filepath)

    with open(filepath, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != len(columns):
            raise ValueError(f"Unexpected columns in {filepath}")

    # Use PostgreSQL COPY with CSV headers.
    column_list = ", ".join(columns)
    query = (
        f"COPY {table} ({column_list}) "
        "FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')"
    )

    with conn.cursor() as cur:
        with cur.copy(query) as copy:
            with open(filepath, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    copy.write(chunk)

        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]

    print(f"[OK] {table}: {count:,} rows")
    return count


def main():
    with psycopg.connect(DATABASE_URL) as conn:
        # Transaction: rollback if any import fails.
        with conn.transaction():
            with conn.cursor() as cur:
                # Child tables must be cleared first.
                cur.execute("""
                    TRUNCATE TABLE
                        occupation_skills,
                        skill_taxonomy,
                        candidates,
                        job_offers,
                        occupations,
                        skills
                    RESTART IDENTITY
                """)

            total = 0
            for table, filepath, columns in DATASETS:
                total += load_dataset(
                    conn, table, filepath, columns
                )

            print(f"\nTOTAL: {total:,} rows")

    print("Data ingestion completed successfully.")


if __name__ == "__main__":
    main()
