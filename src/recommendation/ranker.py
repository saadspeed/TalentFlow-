"""Module 5: Candidate Recommendation and Ranking service.

Reuses Module 4 (`MatchingEngine`) exclusively — never implements a second
scoring formula. Loads real candidates from C3 `candidates_enriched.json`
enriched read-only with PostgreSQL metadata (`category`, `source_id`,
`source_dataset`, `resume_text`), and reuses C2's cached shared E5 embeddings.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from src.matching.adapters import (
    DEFAULT_C3_ENRICHED_PATH,
    DEFAULT_SYNTHETIC_PATH,
    db_candidate_to_profile,
    db_job_to_profile,
    load_c3_enriched_candidates,
    load_synthetic_candidates,
)
from src.matching.engine import MatchingEngine
from src.matching.schemas import CandidateProfile, JobOfferProfile, MatchingConfig, MatchResult
from src.matching.scoring import FORMULA_VERSION
from src.recommendation.schemas import (
    CandidateSource,
    RecommendationItem,
    RecommendationResponse,
)

MAX_TOP_K = 200


class JobNotFoundError(LookupError):
    """Raised when a requested `job_id` does not exist in the job repository."""


def load_job_from_postgres(job_id: str) -> JobOfferProfile:
    """Fetch a single job offer from PostgreSQL (read-only)."""
    from backend.database import get_connection

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, job_title, job_description, company_name, description_length
                FROM job_offers
                WHERE job_id = %s
                """,
                (job_id,),
            )
            row = cur.fetchone()

    if row is None:
        raise JobNotFoundError(f"Job offer '{job_id}' was not found.")
    return db_job_to_profile(row)


def _load_db_candidate_rows_by_id(
    limit: int | None = None,
    *,
    include_resume_text: bool = False,
) -> dict[str, dict]:
    from backend.database import get_connection

    columns = (
        "candidate_id, source_id, source_dataset, resume_text, category"
        if include_resume_text
        else "candidate_id, source_id, source_dataset, category"
    )
    query = f"""
        SELECT {columns}
        FROM candidates
        ORDER BY candidate_id
    """
    params: tuple[int, ...] = ()
    if limit is not None:
        query += " LIMIT %s"
        params = (limit,)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

    return {str(row["candidate_id"]): dict(row) for row in rows}


def load_real_candidates_from_postgres(
    limit: int | None = None,
    *,
    c3_path: str | Path | None = None,
    use_c3: bool = True,
    include_resume_text: bool = False,
) -> list[CandidateProfile]:
    """Load real candidates using C3 enriched profiles merged read-only with PostgreSQL metadata.

    By default, `include_resume_text=False` keeps C3's concise structured profile
    text for E5 encoding (avoiding >512-token truncation and cutting cold CPU
    encode time by ~3.4x). Falls back cleanly to raw PostgreSQL rows if
    `candidates_enriched.json` is missing, or to C3 profiles alone if PostgreSQL
    is unreachable.
    """
    enriched_path = Path(c3_path) if c3_path is not None else DEFAULT_C3_ENRICHED_PATH
    c3_available = use_c3 and enriched_path.exists()

    db_rows_by_id: dict[str, dict] | None = None
    try:
        db_rows_by_id = _load_db_candidate_rows_by_id(
            limit=limit,
            include_resume_text=include_resume_text or not c3_available,
        )
    except Exception:
        db_rows_by_id = None

    if c3_available:
        return load_c3_enriched_candidates(
            path=enriched_path,
            limit=limit,
            db_rows_by_id=db_rows_by_id,
        )

    if db_rows_by_id is not None:
        return [db_candidate_to_profile(row) for row in db_rows_by_id.values()]

    raise RuntimeError(
        "Neither C3 candidates_enriched.json nor PostgreSQL candidates table is available."
    )


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k}.")
    return top_k


def _validate_offset(offset: int) -> int:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be a non-negative integer, got {offset!r}.")
    return offset


def _ranking_sort_key(
    item: tuple[CandidateProfile, MatchResult],
) -> tuple[int, int, float, int, float, str]:
    """Deterministic ordering key with explicit tie-breaking.

    Order:
    1. Non-hard-rejected candidates before hard-rejected candidates.
    2. Available `final_score` before `None`, sorted descending.
    3. Available `skills_score` before `None`, sorted descending.
    4. Ascending `candidate_id` for 100% deterministic tie-breaking.
    """
    cand, match = item
    not_rejected = 0 if not match.hard_rejected else 1
    has_final = 0 if match.final_score is not None else 1
    final_val = -(match.final_score if match.final_score is not None else -1.0)
    has_skills = 0 if match.skills_score is not None else 1
    skills_val = -(match.skills_score if match.skills_score is not None else -1.0)
    return (not_rejected, has_final, final_val, has_skills, skills_val, cand.candidate_id)


def _dedupe_candidates(candidates: Sequence[CandidateProfile]) -> list[CandidateProfile]:
    """Ensure each candidate_id is evaluated at most once per request."""
    seen: set[str] = set()
    unique: list[CandidateProfile] = []
    for cand in candidates:
        if cand.candidate_id not in seen:
            seen.add(cand.candidate_id)
            unique.append(cand)
    return unique


class RecommendationService:
    """Ranks eligible candidates for a given job using Module 4's MatchingEngine."""

    def __init__(
        self,
        engine: MatchingEngine | None = None,
        config: MatchingConfig | None = None,
        job_loader: Callable[[str], JobOfferProfile] | None = None,
        real_candidate_loader: Callable[[], Sequence[CandidateProfile]] | None = None,
        synthetic_path: str | Path | None = None,
    ) -> None:
        self.engine = engine or MatchingEngine(config=config)
        self._job_loader = job_loader or load_job_from_postgres
        self._real_candidate_loader = real_candidate_loader or load_real_candidates_from_postgres
        self.synthetic_path = Path(synthetic_path) if synthetic_path else DEFAULT_SYNTHETIC_PATH

    def _load_candidates(
        self,
        source: CandidateSource,
        synthetic_limit: int | None = None,
    ) -> tuple[list[CandidateProfile], list[str]]:
        warnings: list[str] = []
        pool: list[CandidateProfile] = []

        if source in (CandidateSource.REAL, CandidateSource.BOTH):
            real = list(self._real_candidate_loader())
            pool.extend(real)
            c3_count = sum(1 for c in real if c.skills_extraction_origin == "c3_enriched")
            if real and c3_count == 0:
                warnings.append(
                    "Real candidates loaded without C3 enriched skill_details; "
                    "using fallback ESCO text extraction."
                )

        if source in (CandidateSource.SYNTHETIC, CandidateSource.BOTH):
            synth = load_synthetic_candidates(path=self.synthetic_path, limit=synthetic_limit)
            pool.extend(synth)
            warnings.append(
                f"Included {len(synth)} synthetic candidate(s) from "
                f"{self.synthetic_path.name} (distinguished via is_synthetic=True and synth_ prefix)."
            )

        deduped = _dedupe_candidates(pool)
        if len(deduped) < len(pool):
            warnings.append(
                f"Skipped {len(pool) - len(deduped)} duplicate candidate_id entry(ies) "
                "to avoid redundant scoring."
            )
        return deduped, warnings

    def recommend(
        self,
        job_id: str,
        top_k: int = 10,
        *,
        offset: int = 0,
        source: CandidateSource | str = CandidateSource.REAL,
        synthetic_limit: int | None = None,
        min_score: float | None = None,
        exclude_hard_rejected: bool = False,
    ) -> RecommendationResponse:
        """Retrieve a job, score eligible candidates once via Module 4, and return top K."""
        if not job_id or not str(job_id).strip():
            raise ValueError("job_id must be a non-empty string.")
        job_id = str(job_id).strip()
        validated_top_k = _validate_top_k(top_k)
        validated_offset = _validate_offset(offset)
        resolved_source = source if isinstance(source, CandidateSource) else CandidateSource(source)

        job = self._job_loader(job_id)
        candidates, warnings = self._load_candidates(
            source=resolved_source,
            synthetic_limit=synthetic_limit,
        )

        if not candidates:
            warnings.append("No eligible candidates found in the selected source pool.")
            return RecommendationResponse(
                job_id=job.job_id,
                job_title=job.job_title,
                company_name=job.company_name,
                top_k=validated_top_k,
                offset=validated_offset,
                source=resolved_source,
                total_candidates_evaluated=0,
                total_candidates_eligible=0,
                recommendations=[],
                warnings=warnings,
                formula_version=FORMULA_VERSION,
            )

        score_cache: dict[tuple[str, str], MatchResult] = {}
        raw_results = self.engine.match_batch(candidates, job)
        paired: list[tuple[CandidateProfile, MatchResult]] = []
        for cand, res in zip(candidates, raw_results, strict=True):
            cache_key = (cand.candidate_id, job.job_id)
            score_cache[cache_key] = res
            if exclude_hard_rejected and res.hard_rejected:
                continue
            if min_score is not None and (res.final_score is None or res.final_score < min_score):
                continue
            paired.append((cand, res))

        # Surface engine-level warnings once (e.g., fallback notice, calibration, missing job exp).
        for res in score_cache.values():
            for warn in res.warnings:
                if warn not in warnings and (
                    "TF-IDF fallback" in warn
                    or "C2 shared E5" in warn
                    or "semantic_score_mode" in warn
                    or "linear calibration" in warn
                    or "experience_score is unavailable" in warn
                    or "No explicit mandatory requirements" in warn
                    or "No job skills identified" in warn
                    or "ESCO taxonomy repository is empty" in warn
                ):
                    warnings.append(warn)
            break

        paired.sort(key=_ranking_sort_key)
        page = paired[validated_offset : validated_offset + validated_top_k]

        recommendations = [
            RecommendationItem(
                rank=validated_offset + idx,
                candidate_id=cand.candidate_id,
                source_id=cand.source_id,
                source_dataset=cand.source_dataset,
                is_synthetic=cand.is_synthetic,
                category=cand.category,
                role=cand.role,
                seniority=cand.seniority,
                years_experience=cand.years_experience,
                experience_is_estimated=cand.experience_is_estimated,
                internships_count=len(cand.internships),
                analysis_version=cand.analysis_version,
                final_score=res.final_score,
                semantic_cosine_raw=res.semantic_cosine_raw,
                match=res,
            )
            for idx, (cand, res) in enumerate(page, start=1)
        ]

        return RecommendationResponse(
            job_id=job.job_id,
            job_title=job.job_title,
            company_name=job.company_name,
            top_k=validated_top_k,
            offset=validated_offset,
            source=resolved_source,
            total_candidates_evaluated=len(score_cache),
            total_candidates_eligible=len(paired),
            recommendations=recommendations,
            warnings=warnings,
            formula_version=FORMULA_VERSION,
        )


def recommend_candidates(
    job_id: str,
    top_k: int = 10,
    *,
    offset: int = 0,
    source: CandidateSource | str = CandidateSource.REAL,
    synthetic_limit: int | None = None,
    min_score: float | None = None,
    exclude_hard_rejected: bool = False,
    engine: MatchingEngine | None = None,
    config: MatchingConfig | None = None,
    job_loader: Callable[[str], JobOfferProfile] | None = None,
    real_candidate_loader: Callable[[], Sequence[CandidateProfile]] | None = None,
    synthetic_path: str | Path | None = None,
) -> RecommendationResponse:
    """Public Module 5 API: rank eligible candidates for `job_id` and return top K."""
    service = RecommendationService(
        engine=engine,
        config=config,
        job_loader=job_loader,
        real_candidate_loader=real_candidate_loader,
        synthetic_path=synthetic_path,
    )
    return service.recommend(
        job_id=job_id,
        top_k=top_k,
        offset=offset,
        source=source,
        synthetic_limit=synthetic_limit,
        min_score=min_score,
        exclude_hard_rejected=exclude_hard_rejected,
    )
