"""Phase 1: Data Understanding & Inspection for TalentFlow AI.

Inspects all raw datasets (resumes, job descriptions, ESCO taxonomy,
and synthetic candidates) without modifying raw files or exposing
unmasked personal data.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d[\d\-\.\s\(\)]{7,}\d)")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MOJIBAKE_RE = re.compile(r"[\x80-\x9f]|Ã.|â€|ï¿½|\ufffd")


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def _make_hashable(df: pd.DataFrame) -> pd.DataFrame:
    """Convert unhashable list/ndarray columns to tuples for duplicate checks."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            sample = out[col].dropna().head(1)
            if not sample.empty and hasattr(sample.iloc[0], "__iter__") and not isinstance(sample.iloc[0], (str, bytes)):
                out[col] = out[col].apply(lambda x: tuple(x) if hasattr(x, "__iter__") and not isinstance(x, (str, bytes)) else x)
    return out


def inspect_resumes_csv(path: Path) -> dict[str, Any]:
    """Inspect data/raw/resumes/Resume.csv."""
    df = pd.read_csv(path, encoding="utf-8")
    text_s = df["Resume_str"].astype(str)
    return {
        "name": "Resume.csv",
        "path": str(path),
        "format": "CSV (UTF-8, comma-separated)",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "text_duplicates": int(df["Resume_str"].duplicated().sum()),
        "empty_or_short_text": int((text_s.str.strip().str.len() < 50).sum()),
        "unique_ids": int(df["ID"].nunique()),
        "num_categories": int(df["Category"].nunique()),
        "category_counts": {str(k): int(v) for k, v in df["Category"].value_counts().items()},
        "mojibake_rows": int(text_s.str.contains(MOJIBAKE_RE, na=False).sum()),
        "pii_email_rows": int(text_s.str.contains(EMAIL_RE, na=False).sum()),
        "pii_phone_rows": int(text_s.str.contains(PHONE_RE, na=False).sum()),
        "pii_url_rows": int(text_s.str.contains(URL_RE, na=False).sum()),
    }


def inspect_updated_resumes(path: Path) -> dict[str, Any]:
    """Inspect data/raw/resumes/UpdatedResumeDataSet.txt."""
    df = pd.read_csv(path, encoding="utf-8")
    text_s = df["Resume"].astype(str)
    return {
        "name": "UpdatedResumeDataSet.txt",
        "path": str(path),
        "format": "CSV-formatted TXT (UTF-8, comma-separated)",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "text_duplicates": int(df["Resume"].duplicated().sum()),
        "empty_or_short_text": int((text_s.str.strip().str.len() < 50).sum()),
        "num_categories": int(df["Category"].nunique()),
        "category_counts": {str(k): int(v) for k, v in df["Category"].value_counts().items()},
        "mojibake_rows": int(text_s.str.contains(MOJIBAKE_RE, na=False).sum()),
        "pii_email_rows": int(text_s.str.contains(EMAIL_RE, na=False).sum()),
        "pii_phone_rows": int(text_s.str.contains(PHONE_RE, na=False).sum()),
        "pii_url_rows": int(text_s.str.contains(URL_RE, na=False).sum()),
    }


def inspect_jobs(path: Path) -> dict[str, Any]:
    """Inspect data/raw/job_descriptions/training_data.txt."""
    df = pd.read_csv(path, encoding="utf-8")
    desc_s = df["job_description"].astype(str)
    return {
        "name": "training_data.txt",
        "path": str(path),
        "format": "CSV-formatted TXT (UTF-8, comma-separated)",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "text_duplicates": int(df["job_description"].duplicated().sum()),
        "title_desc_duplicates": int(df.duplicated(subset=["position_title", "job_description"]).sum()),
        "empty_or_short_desc": int((desc_s.str.strip().str.len() < 50).sum()),
        "mojibake_rows": int(desc_s.str.contains(MOJIBAKE_RE, na=False).sum()),
        "unique_companies": int(df["company_name"].nunique()),
        "unique_titles": int(df["position_title"].nunique()),
    }


def inspect_synthetic(path: Path) -> dict[str, Any]:
    """Inspect data/raw/other/train-00000-of-00001.parquet."""
    df = pd.read_parquet(path)
    df_hash = _make_hashable(df)
    return {
        "name": "train-00000-of-00001.parquet",
        "path": str(path),
        "format": "Apache Parquet",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "exact_duplicates": int(df_hash.duplicated().sum()),
        "unique_ids": int(df["resume_id"].nunique()),
        "seniority_counts": {str(k): int(v) for k, v in df["seniority"].value_counts().items()},
        "years_experience_min": int(df["years_experience"].min()),
        "years_experience_max": int(df["years_experience"].max()),
        "num_industries": int(df["industry"].nunique()),
        "num_roles": int(df["role"].nunique()),
        "has_relevance_labels": False,
    }


def inspect_esco(esco_dir: Path) -> dict[str, Any]:
    """Inspect core ESCO taxonomy files in data/raw/esco/Skills Taxonomy-ESCO."""
    skills = pd.read_csv(esco_dir / "skills_en.csv", low_memory=False)
    occ = pd.read_csv(esco_dir / "occupations_en.csv", low_memory=False)
    rel = pd.read_csv(esco_dir / "occupationSkillRelations_en.csv", low_memory=False)
    groups = pd.read_csv(esco_dir / "skillGroups_en.csv", low_memory=False)
    skill_rel = pd.read_csv(esco_dir / "skillSkillRelations_en.csv", low_memory=False)
    broader_skill = pd.read_csv(esco_dir / "broaderRelationsSkillPillar_en.csv", low_memory=False)

    all_csvs = sorted(p.name for p in esco_dir.glob("*.csv"))
    return {
        "name": "ESCO Taxonomy",
        "path": str(esco_dir),
        "total_csv_files": len(all_csvs),
        "files": all_csvs,
        "skills": {
            "rows": int(len(skills)),
            "cols": int(skills.shape[1]),
            "unique_conceptUri": int(skills["conceptUri"].nunique()),
            "duplicate_conceptUri_rows": int(skills["conceptUri"].duplicated(keep=False).sum()),
            "missing_preferredLabel": int(skills["preferredLabel"].isna().sum()),
            "missing_altLabels": int(skills["altLabels"].isna().sum()),
        },
        "occupations": {
            "rows": int(len(occ)),
            "cols": int(occ.shape[1]),
            "unique_conceptUri": int(occ["conceptUri"].nunique()),
            "duplicate_conceptUri_rows": int(occ["conceptUri"].duplicated(keep=False).sum()),
            "missing_preferredLabel": int(occ["preferredLabel"].isna().sum()),
        },
        "occupation_skill_relations": {
            "rows": int(len(rel)),
            "cols": int(rel.shape[1]),
            "exact_duplicates": int(rel.duplicated().sum()),
            "relation_types": {str(k): int(v) for k, v in rel["relationType"].value_counts(dropna=False).items()},
            "missing_occ_refs": int((~rel["occupationUri"].isin(occ["conceptUri"])).sum()),
            "missing_skill_refs": int((~rel["skillUri"].isin(skills["conceptUri"])).sum()),
        },
        "skill_groups": {
            "rows": int(len(groups)),
            "unique_conceptUri": int(groups["conceptUri"].nunique()),
        },
        "skill_skill_relations": {
            "rows": int(len(skill_rel)),
        },
        "broader_relations_skill_pillar": {
            "rows": int(len(broader_skill)),
        },
    }


def run_inspection(root: Path | None = None) -> dict[str, Any]:
    """Run Phase 1 inspection across all raw data sources."""
    root = root or get_project_root()
    raw = root / "data" / "raw"
    return {
        "resume_csv": inspect_resumes_csv(raw / "resumes" / "Resume.csv"),
        "updated_resumes": inspect_updated_resumes(raw / "resumes" / "UpdatedResumeDataSet.txt"),
        "jobs": inspect_jobs(raw / "job_descriptions" / "training_data.txt"),
        "synthetic": inspect_synthetic(raw / "other" / "train-00000-of-00001.parquet"),
        "esco": inspect_esco(raw / "esco" / "Skills Taxonomy-ESCO"),
    }


if __name__ == "__main__":
    import json

    summary = run_inspection()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
