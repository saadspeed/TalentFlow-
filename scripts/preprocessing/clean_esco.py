"""Phases 2D, 3C, 4: ESCO taxonomy cleaning, integration & normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


def _extract_uuid(uri: str) -> str:
    """Extract the trailing UUID/code from an ESCO conceptUri."""
    if not isinstance(uri, str):
        return ""
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _normalize_alt_labels(val: Any) -> str:
    """Normalize newline-separated altLabels into a clean pipe-separated string."""
    if pd.isna(val) or not str(val).strip():
        return ""
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"[\r\n|]+", str(val))]
    parts = [p for p in parts if p]
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return " | ".join(unique)


def run_clean_esco(root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean ESCO skills, occupations, relations, and build unified skills_taxonomy.csv."""
    esco_dir = root / "data" / "raw" / "esco" / "Skills Taxonomy-ESCO"
    out_dir = root / "data" / "processed" / "skills"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Skills
    skills_raw = pd.read_csv(esco_dir / "skills_en.csv", low_memory=False)
    skills_initial = len(skills_raw)
    skills_df = skills_raw.sort_values("modifiedDate", na_position="first").drop_duplicates(
        subset=["conceptUri"], keep="last"
    )
    skills_df = skills_df[skills_df["conceptUri"].notna() & skills_df["preferredLabel"].notna()].copy()
    skills_df["skill_id"] = skills_df["conceptUri"].map(_extract_uuid)
    skills_df["preferred_label"] = skills_df["preferredLabel"].astype(str).str.strip()
    skills_df["alternative_labels"] = skills_df["altLabels"].map(_normalize_alt_labels)

    esco_skills_clean = skills_df[
        [
            "skill_id",
            "conceptUri",
            "preferred_label",
            "alternative_labels",
            "skillType",
            "reuseLevel",
            "status",
            "description",
        ]
    ].reset_index(drop=True)
    esco_skills_clean.to_csv(out_dir / "esco_skills_clean.csv", index=False, encoding="utf-8")

    # 2. Occupations
    occ_raw = pd.read_csv(esco_dir / "occupations_en.csv", low_memory=False)
    occ_initial = len(occ_raw)
    occ_df = occ_raw.sort_values("modifiedDate", na_position="first").drop_duplicates(
        subset=["conceptUri"], keep="last"
    )
    occ_df = occ_df[occ_df["conceptUri"].notna() & occ_df["preferredLabel"].notna()].copy()
    occ_df["occupation_id"] = occ_df["conceptUri"].map(_extract_uuid)
    occ_df["preferred_label"] = occ_df["preferredLabel"].astype(str).str.strip()
    occ_df["alternative_labels"] = occ_df["altLabels"].map(_normalize_alt_labels)

    esco_occupations_clean = occ_df[
        [
            "occupation_id",
            "conceptUri",
            "iscoGroup",
            "code",
            "preferred_label",
            "alternative_labels",
            "status",
            "description",
        ]
    ].reset_index(drop=True)
    esco_occupations_clean.to_csv(out_dir / "esco_occupations_clean.csv", index=False, encoding="utf-8")

    # 3. Occupation-Skill Relations
    rel_raw = pd.read_csv(esco_dir / "occupationSkillRelations_en.csv", low_memory=False)
    rel_initial = len(rel_raw)
    valid_occ = set(esco_occupations_clean["conceptUri"])
    valid_skill = set(esco_skills_clean["conceptUri"])
    rel_df = rel_raw[
        rel_raw["occupationUri"].isin(valid_occ) & rel_raw["skillUri"].isin(valid_skill)
    ].drop_duplicates().copy()
    rel_df["occupation_id"] = rel_df["occupationUri"].map(_extract_uuid)
    rel_df["skill_id"] = rel_df["skillUri"].map(_extract_uuid)
    esco_relations_clean = rel_df[
        [
            "occupation_id",
            "occupationUri",
            "occupationLabel",
            "skill_id",
            "skillUri",
            "skillLabel",
            "relationType",
            "skillType",
        ]
    ].reset_index(drop=True)
    esco_relations_clean.to_csv(out_dir / "esco_relations_clean.csv", index=False, encoding="utf-8")

    # 4. Unified skills_taxonomy.csv with skill_group from broaderRelationsSkillPillar + skillGroups
    groups = pd.read_csv(esco_dir / "skillGroups_en.csv", low_memory=False)
    broader = pd.read_csv(esco_dir / "broaderRelationsSkillPillar_en.csv", low_memory=False)
    group_uris = set(groups["conceptUri"].dropna())
    skill_to_group = (
        broader[broader["broaderUri"].isin(group_uris)][["conceptUri", "broaderLabel"]]
        .dropna()
        .drop_duplicates()
        .groupby("conceptUri")["broaderLabel"]
        .apply(lambda s: " | ".join(sorted(set(s.astype(str).str.strip()))))
        .to_dict()
    )

    skills_taxonomy = pd.DataFrame(
        {
            "skill_id": esco_skills_clean["skill_id"],
            "preferred_label": esco_skills_clean["preferred_label"],
            "alternative_labels": esco_skills_clean["alternative_labels"],
            "skill_group": esco_skills_clean["conceptUri"].map(lambda u: skill_to_group.get(u, "")),
            "source": "ESCO",
        }
    )
    skills_taxonomy.to_csv(out_dir / "skills_taxonomy.csv", index=False, encoding="utf-8")

    summary = {
        "output_dir": str(out_dir),
        "skills": {
            "initial_rows": skills_initial,
            "duplicates_removed": skills_initial - len(esco_skills_clean),
            "final_rows": len(esco_skills_clean),
        },
        "occupations": {
            "initial_rows": occ_initial,
            "duplicates_removed": occ_initial - len(esco_occupations_clean),
            "final_rows": len(esco_occupations_clean),
        },
        "relations": {
            "initial_rows": rel_initial,
            "final_rows": len(esco_relations_clean),
            "relation_types": {str(k): int(v) for k, v in esco_relations_clean["relationType"].value_counts().items()},
        },
        "skills_taxonomy": {
            "final_rows": len(skills_taxonomy),
            "with_skill_group": int((skills_taxonomy["skill_group"] != "").sum()),
        },
    }
    tables = {
        "esco_skills_clean": esco_skills_clean,
        "esco_occupations_clean": esco_occupations_clean,
        "esco_relations_clean": esco_relations_clean,
        "skills_taxonomy": skills_taxonomy,
    }
    return tables, summary
