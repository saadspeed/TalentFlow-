"""Phases 2C, 3B, 4: Job descriptions cleaning, integration & normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import ftfy
import pandas as pd

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_job_text(text: str) -> str:
    """Fix encoding, remove control characters, and normalize whitespace while preserving tech terms."""
    if not isinstance(text, str):
        return ""
    text = ftfy.fix_text(text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def run_clean_jobs(root: Path, min_desc_length: int = 50) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and normalize job descriptions from data/raw/job_descriptions/training_data.txt."""
    raw_path = root / "data" / "raw" / "job_descriptions" / "training_data.txt"
    out_path = root / "data" / "processed" / "job_descriptions" / "job_descriptions_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, encoding="utf-8")
    initial_rows = len(df)

    cleaned = pd.DataFrame(
        {
            "job_title": df["position_title"].astype(str).map(clean_job_text),
            "job_description": df["job_description"].astype(str).map(clean_job_text),
            "company_name": df["company_name"].astype(str).map(clean_job_text),
        }
    )

    unusable_mask = (cleaned["job_description"].str.len() < min_desc_length) | (
        cleaned["job_title"].str.len() < 2
    )
    dropped_unusable = int(unusable_mask.sum())
    cleaned = cleaned[~unusable_mask].copy()

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["job_title", "job_description"], keep="first").reset_index(drop=True)
    dropped_dups = before_dedup - len(cleaned)

    cleaned["description_length"] = cleaned["job_description"].str.len()
    cleaned.insert(0, "job_id", [f"job_{i + 1:05d}" for i in range(len(cleaned))])
    cleaned = cleaned[["job_id", "job_title", "job_description", "company_name", "description_length"]]

    cleaned.to_csv(out_path, index=False, encoding="utf-8")

    summary = {
        "output_path": str(out_path),
        "initial_rows": initial_rows,
        "dropped_unusable_or_short": dropped_unusable,
        "dropped_duplicates": dropped_dups,
        "final_rows": int(len(cleaned)),
        "unique_titles": int(cleaned["job_title"].nunique()),
        "unique_companies": int(cleaned["company_name"].nunique()),
    }
    return cleaned, summary
