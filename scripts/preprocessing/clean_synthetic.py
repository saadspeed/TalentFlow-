"""Phases 2E, 3D, 4: Synthetic candidate profiles cleaning & normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import ftfy
import pandas as pd


def _clean_str(val: Any) -> str:
    if pd.isna(val):
        return ""
    s = ftfy.fix_text(str(val))
    return re.sub(r"\s+", " ", s).strip()


def _clean_str_list(val: Any, deduplicate: bool = False) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    items = [_clean_str(x) for x in val]
    items = [x for x in items if x]
    if not deduplicate:
        return items
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def run_clean_synthetic(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and normalize synthetic candidate profiles without merging with text resumes."""
    raw_path = root / "data" / "raw" / "other" / "train-00000-of-00001.parquet"
    out_path = root / "data" / "processed" / "synthetic" / "synthetic_candidates_clean.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(raw_path)
    initial_rows = len(df)

    cleaned = df.copy()
    for col in ["resume_id", "role", "seniority", "industry", "education", "summary"]:
        cleaned[col] = cleaned[col].map(_clean_str)

    cleaned["years_experience"] = pd.to_numeric(cleaned["years_experience"], errors="coerce").fillna(0).astype("int64")
    cleaned["skills"] = cleaned["skills"].map(lambda x: _clean_str_list(x, deduplicate=True))
    cleaned["experience_bullets"] = cleaned["experience_bullets"].map(lambda x: _clean_str_list(x, deduplicate=False))

    # Drop any rows missing resume_id or having negative experience
    valid_mask = (cleaned["resume_id"] != "") & (cleaned["years_experience"] >= 0)
    dropped_invalid = int((~valid_mask).sum())
    cleaned = cleaned[valid_mask].drop_duplicates(subset=["resume_id"], keep="first").reset_index(drop=True)

    cleaned.to_parquet(out_path, index=False)

    summary = {
        "output_path": str(out_path),
        "initial_rows": initial_rows,
        "dropped_invalid_or_dup_id": dropped_invalid + (initial_rows - dropped_invalid - len(cleaned)),
        "final_rows": int(len(cleaned)),
        "unique_roles": int(cleaned["role"].nunique()),
        "unique_industries": int(cleaned["industry"].nunique()),
        "seniority_counts": {str(k): int(v) for k, v in cleaned["seniority"].value_counts().items()},
    }
    return cleaned, summary
