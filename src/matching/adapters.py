"""Data adapters converting real DB records, C3 enriched JSON profiles,
synthetic Parquet rows, and external payloads into Module 4 internal schemas.

IMPORTANT:
- Real candidate records use `candidate_id` (`cand_XXXXX`).
- C3 enriched profiles (`candidates_enriched.json`) are the authoritative source
  for real extracted skills (`skill_details`, `esco_skill_ids`), experience
  (`years_experience`, `experience_is_estimated`, `internships` kept separate),
  and diplomas (`education`).
- Synthetic records preserve `resume_id` as `source_id` and receive a distinct
  namespaced `candidate_id` (`synth_<resume_id>`) so real and synthetic IDs are
  never confused.
- Synthetic records are NEVER inserted into the PostgreSQL `candidates` table.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.matching.schemas import C3SkillDetail, CandidateProfile, JobOfferProfile

ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_SYNTHETIC_PATH = (
    ROOT_DIR / "data" / "processed" / "synthetic" / "synthetic_candidates_clean.parquet"
)

DEFAULT_C3_ENRICHED_PATH = (
    ROOT_DIR / "data" / "processed" / "resumes" / "candidates_enriched.json"
)

SYNTHETIC_ID_PREFIX = "synth_"

_C3_CACHE_LOCK = threading.Lock()
_C3_CACHE: dict[str, tuple[tuple[int, int], list[dict[str, Any]]]] = {}


def _to_clean_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text if text else None


def _to_clean_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        raw_items = value.tolist()
    elif isinstance(value, str):
        raw_items = [part.strip() for part in value.replace("|", ",").split(",")]
    elif isinstance(value, Sequence):
        raw_items = list(value)
    else:
        return []

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_items:
        text = _to_clean_str(item)
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _to_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or num < 0:
        return None
    return num


def _parse_c3_skill_details(raw_details: Any) -> list[C3SkillDetail]:
    if not isinstance(raw_details, Sequence) or isinstance(raw_details, (str, bytes)):
        return []
    parsed: list[C3SkillDetail] = []
    for entry in raw_details:
        if not isinstance(entry, Mapping):
            continue
        name = _to_clean_str(entry.get("name"))
        if not name:
            continue
        skill_id = _to_clean_str(entry.get("skill_id"))
        esco_label = _to_clean_str(entry.get("esco_label"))
        parsed.append(C3SkillDetail(name=name, skill_id=skill_id, esco_label=esco_label))
    return parsed


def db_candidate_to_profile(row: Mapping[str, Any]) -> CandidateProfile:
    """Adapt a row from PostgreSQL `candidates` table into CandidateProfile."""
    return CandidateProfile(
        candidate_id=str(row["candidate_id"]),
        source_id=_to_clean_str(row.get("source_id")),
        source_dataset=_to_clean_str(row.get("source_dataset")) or "postgresql:candidates",
        is_synthetic=False,
        category=_to_clean_str(row.get("category")),
        resume_text=_to_clean_str(row.get("resume_text")),
        metadata={"origin": "postgresql", "table": "candidates"},
    )


def c3_profile_to_candidate(
    record: Mapping[str, Any],
    *,
    category: str | None = None,
    source_id: str | None = None,
    source_dataset: str | None = None,
    resume_text: str | None = None,
) -> CandidateProfile:
    """Adapt an official C3 `candidates_enriched.json` record into CandidateProfile.

    Strictly follows `docs/cv_analysis/CONTRAT_JSON.md`:
    - `skill_details` is authoritative (preserves ESCO `skill_id` and `null` mappings).
    - `esco_skill_ids` is deduplicated.
    - `years_experience = None` stays `None` (unknown, NOT 0).
    - `experience_is_estimated` and `experience_reference_date` are preserved.
    - `internships` are kept strictly separate and never summed into `years_experience`.
    """
    candidate_id = _to_clean_str(record.get("candidate_id"))
    if not candidate_id:
        raise ValueError("C3 enriched record is missing required field 'candidate_id'.")

    skill_details = _parse_c3_skill_details(record.get("skill_details"))
    skills = _to_clean_str_list(record.get("skills"))
    if not skills and skill_details:
        skills = [d.name for d in skill_details]

    raw_esco_ids = record.get("esco_skill_ids") or []
    esco_skill_ids = list(
        dict.fromkeys(
            sid
            for sid in (_to_clean_str(x) for x in raw_esco_ids)
            if sid
        )
    )
    if not esco_skill_ids and skill_details:
        esco_skill_ids = list(
            dict.fromkeys(d.skill_id for d in skill_details if d.skill_id)
        )

    raw_edu = record.get("education")
    if isinstance(raw_edu, list):
        education_items = _to_clean_str_list(raw_edu)
        education_str = " | ".join(education_items) if education_items else None
    else:
        education_str = _to_clean_str(raw_edu)
        education_items = [education_str] if education_str else []

    job_titles = _to_clean_str_list(record.get("job_titles"))
    raw_internships = record.get("internships")
    internships = (
        [dict(item) for item in raw_internships if isinstance(item, Mapping)]
        if isinstance(raw_internships, Sequence) and not isinstance(raw_internships, (str, bytes))
        else []
    )

    return CandidateProfile(
        candidate_id=candidate_id,
        source_id=source_id or _to_clean_str(record.get("source_id")),
        source_dataset=source_dataset or "candidates_enriched.json",
        is_synthetic=False,
        category=category or _to_clean_str(record.get("category")),
        role=job_titles[0] if job_titles else _to_clean_str(record.get("role")),
        years_experience=_to_optional_float(record.get("years_experience")),
        experience_is_estimated=bool(record.get("experience_is_estimated", False)),
        experience_reference_date=_to_clean_str(record.get("experience_reference_date")),
        internships=internships,
        education=education_str,
        education_items=education_items,
        job_titles=job_titles,
        skills=skills,
        esco_skill_ids=esco_skill_ids,
        skill_details=skill_details,
        analysis_version=_to_clean_str(record.get("analysis_version")),
        skills_extraction_origin="c3_enriched",
        resume_text=resume_text or _to_clean_str(record.get("resume_text")),
        metadata={
            "origin": "c3_enriched",
            "analysis_version": _to_clean_str(record.get("analysis_version")),
            "has_db_resume_text": bool(resume_text),
        },
    )


def _read_c3_json_cached(path: Path) -> list[dict[str, Any]]:
    stat = path.stat()
    fingerprint = (stat.st_mtime_ns, stat.st_size)
    key = str(path.resolve())
    with _C3_CACHE_LOCK:
        cached = _C3_CACHE.get(key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}.")
        _C3_CACHE[key] = (fingerprint, data)
        return data


def load_c3_enriched_candidates(
    path: str | Path | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
    db_rows_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[CandidateProfile]:
    """Load and adapt C3 enriched profiles (cached in memory by file mtime+size)."""
    json_path = Path(path) if path is not None else DEFAULT_C3_ENRICHED_PATH
    if not json_path.exists():
        raise FileNotFoundError(f"C3 enriched candidates file not found: {json_path}")
    if offset < 0:
        raise ValueError("offset must be >= 0.")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0.")

    raw_records = _read_c3_json_cached(json_path)
    sliced = raw_records[offset:]
    if limit is not None:
        sliced = sliced[:limit]

    profiles: list[CandidateProfile] = []
    for record in sliced:
        if not isinstance(record, Mapping):
            continue
        cid = _to_clean_str(record.get("candidate_id"))
        db_row = db_rows_by_id.get(cid) if (db_rows_by_id and cid) else None
        profiles.append(
            c3_profile_to_candidate(
                record,
                category=_to_clean_str(db_row.get("category")) if db_row else None,
                source_id=_to_clean_str(db_row.get("source_id")) if db_row else None,
                source_dataset=_to_clean_str(db_row.get("source_dataset")) if db_row else None,
                resume_text=_to_clean_str(db_row.get("resume_text")) if db_row else None,
            )
        )
    return profiles


def clear_c3_cache() -> None:
    """Clear the cached C3 JSON payload (useful in tests)."""
    with _C3_CACHE_LOCK:
        _C3_CACHE.clear()


def db_job_to_profile(row: Mapping[str, Any]) -> JobOfferProfile:
    """Adapt a row from PostgreSQL `job_offers` table into JobOfferProfile."""
    return JobOfferProfile(
        job_id=str(row["job_id"]),
        job_title=str(row["job_title"]),
        company_name=_to_clean_str(row.get("company_name")),
        job_description=_to_clean_str(row.get("job_description")) or "",
        metadata={
            "origin": "postgresql",
            "table": "job_offers",
            "description_length": row.get("description_length"),
        },
    )


def synthetic_row_to_profile(row: Mapping[str, Any]) -> CandidateProfile:
    """Adapt a single synthetic candidate row into CandidateProfile.

    Preserves `resume_id` explicitly as `source_id` and namespaces
    `candidate_id` as `synth_<resume_id>` to avoid collisions with real IDs.
    """
    resume_id = _to_clean_str(row.get("resume_id"))
    if not resume_id:
        raise ValueError("Synthetic candidate row is missing required field 'resume_id'.")

    namespaced_id = (
        resume_id
        if resume_id.startswith(SYNTHETIC_ID_PREFIX)
        else f"{SYNTHETIC_ID_PREFIX}{resume_id}"
    )

    return CandidateProfile(
        candidate_id=namespaced_id,
        source_id=resume_id,
        source_dataset="synthetic_candidates_clean.parquet",
        is_synthetic=True,
        role=_to_clean_str(row.get("role")),
        seniority=_to_clean_str(row.get("seniority")),
        years_experience=_to_optional_float(row.get("years_experience")),
        industry=_to_clean_str(row.get("industry")),
        education=_to_clean_str(row.get("education")),
        education_items=[_to_clean_str(row.get("education"))] if _to_clean_str(row.get("education")) else [],
        skills=_to_clean_str_list(row.get("skills")),
        skills_extraction_origin="structured",
        summary=_to_clean_str(row.get("summary")),
        experience_bullets=_to_clean_str_list(row.get("experience_bullets")),
        metadata={
            "origin": "synthetic_parquet",
            "resume_id": resume_id,
        },
    )


def load_synthetic_candidates(
    path: str | Path | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[CandidateProfile]:
    """Load and adapt synthetic candidates from Parquet without modifying PostgreSQL."""
    parquet_path = Path(path) if path is not None else DEFAULT_SYNTHETIC_PATH
    if not parquet_path.exists():
        raise FileNotFoundError(f"Synthetic candidates dataset not found: {parquet_path}")
    if offset < 0:
        raise ValueError("offset must be >= 0.")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0.")

    df = pd.read_parquet(parquet_path)
    if offset:
        df = df.iloc[offset:]
    if limit is not None:
        df = df.iloc[:limit]

    return [synthetic_row_to_profile(record) for record in df.to_dict(orient="records")]


def coerce_candidate_profile(candidate: CandidateProfile | Mapping[str, Any]) -> CandidateProfile:
    """Convert a CandidateProfile or raw mapping (C3, real DB, synthetic, or external) cleanly."""
    if isinstance(candidate, CandidateProfile):
        return candidate
    if not isinstance(candidate, Mapping):
        raise TypeError(
            f"Expected CandidateProfile or mapping, got {type(candidate).__name__}."
        )
    if "skill_details" in candidate or "analysis_version" in candidate or "esco_skill_ids" in candidate:
        return c3_profile_to_candidate(candidate)
    if "resume_id" in candidate and "candidate_id" not in candidate:
        return synthetic_row_to_profile(candidate)
    if "source_dataset" in candidate and "resume_text" in candidate and "skills" not in candidate:
        return db_candidate_to_profile(candidate)
    return CandidateProfile.model_validate(dict(candidate))


def coerce_job_profile(job: JobOfferProfile | Mapping[str, Any]) -> JobOfferProfile:
    """Convert a JobOfferProfile or raw mapping into JobOfferProfile."""
    if isinstance(job, JobOfferProfile):
        return job
    if not isinstance(job, Mapping):
        raise TypeError(f"Expected JobOfferProfile or mapping, got {type(job).__name__}.")
    return JobOfferProfile.model_validate(dict(job))


def external_parsed_cv_adapter(payload: Mapping[str, Any]) -> CandidateProfile:
    """Adapter for Team Member 3's CV parsing output (supports C3 v5 and legacy aliases)."""
    if "skill_details" in payload or "analysis_version" in payload:
        return c3_profile_to_candidate(payload)

    candidate_id = (
        _to_clean_str(payload.get("candidate_id"))
        or _to_clean_str(payload.get("id"))
        or _to_clean_str(payload.get("resume_id"))
    )
    if not candidate_id:
        raise ValueError("External CV payload must include candidate_id, id, or resume_id.")

    raw_skills = (
        payload.get("skills")
        or payload.get("extracted_skills")
        or payload.get("normalized_skills")
        or []
    )
    years = payload.get("years_experience")
    if years is None:
        years = payload.get("experience_years")
    if years is None:
        years = payload.get("total_experience_years")

    raw_edu = payload.get("education")
    if isinstance(raw_edu, list):
        edu_items = _to_clean_str_list(raw_edu)
        edu_str = " | ".join(edu_items) if edu_items else None
    else:
        edu_str = _to_clean_str(raw_edu)
        edu_items = [edu_str] if edu_str else []

    job_titles = _to_clean_str_list(payload.get("job_titles"))

    return CandidateProfile(
        candidate_id=candidate_id,
        source_id=_to_clean_str(payload.get("source_id")) or _to_clean_str(payload.get("resume_id")),
        source_dataset=_to_clean_str(payload.get("source_dataset")) or "team3_parser",
        is_synthetic=bool(payload.get("is_synthetic", False)),
        category=_to_clean_str(payload.get("category")),
        role=(
            _to_clean_str(payload.get("role"))
            or _to_clean_str(payload.get("current_title"))
            or (job_titles[0] if job_titles else None)
        ),
        seniority=_to_clean_str(payload.get("seniority")),
        years_experience=_to_optional_float(years),
        experience_is_estimated=bool(payload.get("experience_is_estimated", False)),
        experience_reference_date=_to_clean_str(payload.get("experience_reference_date")),
        internships=(
            [dict(item) for item in payload.get("internships", []) if isinstance(item, Mapping)]
            if isinstance(payload.get("internships"), Sequence)
            and not isinstance(payload.get("internships"), (str, bytes))
            else []
        ),
        industry=_to_clean_str(payload.get("industry")),
        education=edu_str,
        education_items=edu_items,
        job_titles=job_titles,
        skills=_to_clean_str_list(raw_skills),
        esco_skill_ids=_to_clean_str_list(payload.get("esco_skill_ids")),
        skill_details=_parse_c3_skill_details(payload.get("skill_details")),
        analysis_version=_to_clean_str(payload.get("analysis_version")),
        skills_extraction_origin="c3_enriched" if payload.get("skill_details") else "team3_adapter",
        summary=_to_clean_str(payload.get("summary")),
        experience_bullets=_to_clean_str_list(payload.get("experience_bullets")),
        resume_text=_to_clean_str(payload.get("resume_text")) or _to_clean_str(payload.get("raw_text")),
        embedding=payload.get("embedding"),
        metadata={"origin": "team3_adapter"},
    )
