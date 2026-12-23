"""Phase 5: Automated schema, integrity, and privacy validation for processed datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from scripts.preprocessing.clean_resumes import EMAIL_RE, PHONE_RE, URL_RE


def validate_resumes(path: Path) -> dict[str, Any]:
    """Validate resumes_clean.csv against its contract."""
    df = pd.read_csv(path, encoding="utf-8")
    required = ["candidate_id", "source_id", "source_dataset", "resume_text", "category"]
    checks = {
        "file_exists": path.exists(),
        "required_columns_present": all(c in df.columns for c in required),
        "non_empty_rows": len(df) > 0,
        "candidate_id_non_null": int(df["candidate_id"].isna().sum()) == 0,
        "candidate_id_unique": df["candidate_id"].is_unique,
        "resume_text_usable": int((df["resume_text"].astype(str).str.len() < 50).sum()) == 0,
        "no_duplicate_resumes": int(df["resume_text"].duplicated().sum()) == 0,
        "provenance_preserved": set(df["source_dataset"].unique()).issubset(
            {"Resume.csv", "UpdatedResumeDataSet.txt"}
        ),
        "zero_residual_emails": int(df["resume_text"].str.contains(EMAIL_RE, na=False).sum()) == 0,
        "zero_residual_urls": int(df["resume_text"].str.contains(URL_RE, na=False).sum()) == 0,
        "zero_residual_phones": int(df["resume_text"].str.contains(PHONE_RE, na=False).sum()) == 0,
    }
    return {"dataset": "resumes_clean.csv", "rows": len(df), "checks": checks, "passed": all(checks.values())}


def validate_jobs(path: Path) -> dict[str, Any]:
    """Validate job_descriptions_clean.csv against its contract."""
    df = pd.read_csv(path, encoding="utf-8")
    required = ["job_id", "job_title", "job_description", "company_name", "description_length"]
    checks = {
        "file_exists": path.exists(),
        "required_columns_present": all(c in df.columns for c in required),
        "non_empty_rows": len(df) > 0,
        "job_id_non_null": int(df["job_id"].isna().sum()) == 0,
        "job_id_unique": df["job_id"].is_unique,
        "job_title_non_empty": int((df["job_title"].astype(str).str.strip().str.len() < 2).sum()) == 0,
        "job_description_usable": int((df["job_description"].astype(str).str.len() < 50).sum()) == 0,
        "no_duplicate_title_desc": int(df.duplicated(subset=["job_title", "job_description"]).sum()) == 0,
    }
    return {
        "dataset": "job_descriptions_clean.csv",
        "rows": len(df),
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_esco(skills_dir: Path) -> dict[str, Any]:
    """Validate ESCO processed tables and referential integrity."""
    skills = pd.read_csv(skills_dir / "esco_skills_clean.csv", low_memory=False)
    occ = pd.read_csv(skills_dir / "esco_occupations_clean.csv", low_memory=False)
    rel = pd.read_csv(skills_dir / "esco_relations_clean.csv", low_memory=False)
    tax = pd.read_csv(skills_dir / "skills_taxonomy.csv", low_memory=False)

    tax_cols = ["skill_id", "preferred_label", "alternative_labels", "skill_group", "source"]
    checks = {
        "skills_id_unique": skills["skill_id"].is_unique,
        "skills_uri_unique": skills["conceptUri"].is_unique,
        "skills_label_non_null": int(skills["preferred_label"].isna().sum()) == 0,
        "occ_id_unique": occ["occupation_id"].is_unique,
        "occ_uri_unique": occ["conceptUri"].is_unique,
        "occ_label_non_null": int(occ["preferred_label"].isna().sum()) == 0,
        "rel_occ_referential_integrity": int((~rel["occupationUri"].isin(occ["conceptUri"])).sum()) == 0,
        "rel_skill_referential_integrity": int((~rel["skillUri"].isin(skills["conceptUri"])).sum()) == 0,
        "rel_valid_relation_types": set(rel["relationType"].unique()).issubset({"essential", "optional"}),
        "taxonomy_columns_present": list(tax.columns) == tax_cols,
        "taxonomy_id_unique": tax["skill_id"].is_unique,
        "taxonomy_matches_skills_count": len(tax) == len(skills),
    }
    return {
        "dataset": "ESCO processed tables",
        "rows": {
            "skills": len(skills),
            "occupations": len(occ),
            "relations": len(rel),
            "taxonomy": len(tax),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_synthetic(path: Path) -> dict[str, Any]:
    """Validate synthetic_candidates_clean.parquet against its contract."""
    df = pd.read_parquet(path)
    required = [
        "resume_id",
        "role",
        "seniority",
        "years_experience",
        "industry",
        "education",
        "skills",
        "summary",
        "experience_bullets",
    ]
    checks = {
        "file_exists": path.exists(),
        "required_columns_present": all(c in df.columns for c in required),
        "non_empty_rows": len(df) > 0,
        "resume_id_non_null": int(df["resume_id"].isna().sum()) == 0,
        "resume_id_unique": df["resume_id"].is_unique,
        "years_experience_non_negative": bool((df["years_experience"] >= 0).all()),
        "valid_seniority": set(df["seniority"].unique()).issubset({"Junior", "Mid", "Senior"}),
    }
    return {
        "dataset": "synthetic_candidates_clean.parquet",
        "rows": len(df),
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_all_validations(root: Path) -> dict[str, Any]:
    """Run Phase 5 validations across all processed outputs."""
    proc = root / "data" / "processed"
    results = [
        validate_resumes(proc / "resumes" / "resumes_clean.csv"),
        validate_jobs(proc / "job_descriptions" / "job_descriptions_clean.csv"),
        validate_esco(proc / "skills"),
        validate_synthetic(proc / "synthetic" / "synthetic_candidates_clean.parquet"),
    ]
    return {
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }
