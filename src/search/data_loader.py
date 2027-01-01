"""Chargement des candidats depuis `resumes_clean.csv` et sources optionnelles.

Sources supportées :
1. `data/processed/resumes/resumes_clean.csv` (source principale hors-ligne).
2. PostgreSQL existant (lecture seule uniquement, si configuré et demandé).
3. Fichier JSON optionnel de profils enrichis du camarade 3 (Yassir).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.schemas import CandidateProfile
from src.search.text_processing import normalize_category_value

logger = logging.getLogger(__name__)

REQUIRED_RESUME_COLUMNS = ("candidate_id", "resume_text", "category")


def load_candidates_from_csv(
    csv_path: Path | str | None = None,
    *,
    config: SearchConfig = DEFAULT_CONFIG,
) -> list[CandidateProfile]:
    """Charge et valide les CV nettoyés depuis le fichier CSV principal."""
    path = Path(csv_path) if csv_path else config.resumes_csv_path
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier de CV nettoyés introuvable : {path}. "
            "Exécutez le pipeline de prétraitement ou configurez TALENTFLOW_RESUMES_CSV."
        )

    df = pd.read_csv(path, encoding="utf-8")
    missing = [col for col in REQUIRED_RESUME_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes requises manquantes dans {path} : {missing}")

    candidates: list[CandidateProfile] = []
    seen_ids: set[str] = set()
    for _, row in df.iterrows():
        cid = str(row["candidate_id"]).strip() if pd.notna(row["candidate_id"]) else ""
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)

        text = str(row["resume_text"]) if pd.notna(row["resume_text"]) else ""
        category = normalize_category_value(str(row["category"])) if pd.notna(row["category"]) else None
        source_dataset = str(row["source_dataset"]) if "source_dataset" in df.columns and pd.notna(row["source_dataset"]) else None
        source_id = str(row["source_id"]) if "source_id" in df.columns and pd.notna(row["source_id"]) else None

        candidates.append(
            CandidateProfile(
                candidate_id=cid,
                category=category,
                resume_text=text,
                source_dataset=source_dataset,
                source_id=source_id,
            )
        )

    logger.info("Chargement de %d candidats depuis %s", len(candidates), path)
    return candidates


def load_enriched_profiles(
    enriched_path: Path | str | None = None,
    *,
    config: SearchConfig = DEFAULT_CONFIG,
) -> dict[str, dict[str, Any]]:
    """Charge les profils structurés du module 3 s'ils existent.

    Format attendu (liste d'objets JSON ou dict indexé par `candidate_id`) :
    `skills`, `years_experience`, `education`, `job_titles`.
    """
    path = Path(enriched_path) if enriched_path else config.enriched_profiles_path
    if not path.exists():
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Impossible de charger les profils enrichis (%s) : %s", path, exc)
        return {}

    mapping: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("candidate_id"):
                mapping[str(item["candidate_id"])] = item
    elif isinstance(raw, dict):
        for cid, item in raw.items():
            if isinstance(item, dict):
                mapping[str(cid)] = item

    logger.info("Profils enrichis (module 3) chargés : %d", len(mapping))
    return mapping


def merge_enriched_profiles(
    candidates: list[CandidateProfile],
    enriched: dict[str, dict[str, Any]],
) -> list[CandidateProfile]:
    """Enrichit sans inventer de valeurs manquantes les profils existants."""
    if not enriched:
        return candidates

    merged: list[CandidateProfile] = []
    for cand in candidates:
        extra = enriched.get(cand.candidate_id)
        if not extra:
            merged.append(cand)
            continue

        skills = extra.get("skills")
        education = extra.get("education")
        job_titles = extra.get("job_titles")
        years_exp = extra.get("years_experience")

        merged.append(
            cand.model_copy(
                update={
                    "skills": [str(s) for s in skills] if isinstance(skills, list) else cand.skills,
                    "years_experience": float(years_exp) if isinstance(years_exp, (int, float)) else cand.years_experience,
                    "education": [str(e) for e in education] if isinstance(education, list) else cand.education,
                    "job_titles": [str(t) for t in job_titles] if isinstance(job_titles, list) else cand.job_titles,
                }
            )
        )
    return merged


def load_candidates_from_postgres() -> list[CandidateProfile]:
    """Lit les candidats depuis la base PostgreSQL existante en lecture seule.

    Ne crée aucune table et ne modifie jamais les données existantes.
    """
    try:
        from backend.database import get_connection
    except Exception as exc:
        raise RuntimeError(f"Module backend.database indisponible : {exc}") from exc

    query = """
        SELECT candidate_id, source_id, source_dataset, category, resume_text
        FROM candidates
        ORDER BY candidate_id
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()

    candidates: list[CandidateProfile] = []
    for row in rows:
        if isinstance(row, dict):
            cid = str(row["candidate_id"])
            source_id = str(row["source_id"]) if row.get("source_id") is not None else None
            source_dataset = row.get("source_dataset")
            category = normalize_category_value(row.get("category"))
            resume_text = row.get("resume_text") or ""
        else:
            cid, raw_source_id, source_dataset, raw_cat, resume_text = row
            cid = str(cid)
            source_id = str(raw_source_id) if raw_source_id is not None else None
            category = normalize_category_value(raw_cat)
            resume_text = resume_text or ""

        candidates.append(
            CandidateProfile(
                candidate_id=cid,
                source_id=source_id,
                source_dataset=source_dataset,
                category=category,
                resume_text=str(resume_text),
            )
        )
    logger.info("Chargement de %d candidats depuis PostgreSQL", len(candidates))
    return candidates


def load_candidates(
    *,
    source: str = "auto",
    csv_path: Path | str | None = None,
    enriched_path: Path | str | None = None,
    config: SearchConfig = DEFAULT_CONFIG,
) -> list[CandidateProfile]:
    """Point d'entrée unique pour charger les candidats.

    Args:
        source: `"csv"`, `"postgres"` ou `"auto"` (CSV prioritaire, fallback PostgreSQL).
    """
    if source == "postgres":
        candidates = load_candidates_from_postgres()
    elif source == "csv":
        candidates = load_candidates_from_csv(csv_path, config=config)
    elif source == "auto":
        if (Path(csv_path) if csv_path else config.resumes_csv_path).exists():
            candidates = load_candidates_from_csv(csv_path, config=config)
        elif os.getenv("DATABASE_URL") or os.getenv("POSTGRES_HOST"):
            candidates = load_candidates_from_postgres()
        else:
            candidates = load_candidates_from_csv(csv_path, config=config)
    else:
        raise ValueError(f"Source de données non supportée : {source}")

    enriched = load_enriched_profiles(enriched_path, config=config)
    return merge_enriched_profiles(candidates, enriched)


def dataset_fingerprint(candidates: list[CandidateProfile]) -> dict[str, Any]:
    """Calcule une empreinte SHA-256 déterministe sur le contenu réel du corpus.

    Inclut pour chaque candidat (trié par `candidate_id`) :
    - `candidate_id`, `category`, `source_dataset`, `source_id`
    - le hash SHA-256 du texte intégral du CV (`resume_text`)
    - les champs enrichis optionnels du module 3 (`skills`, `years_experience`,
      `education`, `job_titles`).
    """
    import hashlib

    h = hashlib.sha256()
    for cand in sorted(candidates, key=lambda c: c.candidate_id):
        text_hash = hashlib.sha256((cand.resume_text or "").encode("utf-8")).hexdigest()
        record = {
            "candidate_id": cand.candidate_id,
            "category": cand.category or "",
            "source_dataset": cand.source_dataset or "",
            "source_id": cand.source_id or "",
            "resume_sha256": text_hash,
            "skills": sorted(str(s) for s in cand.skills) if cand.skills else [],
            "years_experience": cand.years_experience,
            "education": sorted(str(e) for e in cand.education) if cand.education else [],
            "job_titles": sorted(str(t) for t in cand.job_titles) if cand.job_titles else [],
        }
        h.update(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return {
        "num_candidates": len(candidates),
        "corpus_sha256": h.hexdigest(),
    }
