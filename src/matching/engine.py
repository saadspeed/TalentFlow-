"""Core Module 4 Matching Engine and public `match_candidate(candidate, job)` function."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.matching.adapters import coerce_candidate_profile, coerce_job_profile
from src.matching.embedding_adapter import (
    EmbeddingProvider,
    NullEmbeddingProvider,
    TfIdfLexicalFallbackProvider,
    get_shared_c2_provider,
)
from src.matching.esco_repository import EscoRepository, normalize_skill_text
from src.matching.experience_matcher import ExperienceMatcher
from src.matching.mandatory_matcher import (
    MandatoryRequirementsMatcher,
    extract_mandatory_text_section,
)
from src.matching.schemas import (
    CandidateProfile,
    JobOfferProfile,
    MatchResult,
    MatchingConfig,
    SemanticSimilarityResult,
)
from src.matching.scoring import FORMULA_VERSION, build_explanation, compute_weighted_score
from src.matching.skills_matcher import SkillsMatcher


@dataclass
class PreparedJobContext:
    """Pre-extracted job features reused across many candidates during ranking."""

    job: JobOfferProfile
    required_skills: list[str]
    optional_skills: list[str]
    skills_source: str
    extracted_mandatory_skills: list[str]
    extracted_optional_skills: list[str]
    extraction_warnings: list[str]


def _dedupe_warnings(warnings: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for msg in warnings:
        if msg and msg not in seen:
            seen.add(msg)
            result.append(msg)
    return result


def _resolve_embedding_provider(
    config: MatchingConfig,
    explicit_provider: EmbeddingProvider | None,
) -> EmbeddingProvider:
    if explicit_provider is not None:
        return explicit_provider
    if config.embedding_backend == "c2_e5":
        return get_shared_c2_provider(
            score_mode=config.semantic_score_mode,
            calibration_min=config.semantic_calibration_min,
            calibration_max=config.semantic_calibration_max,
        )
    if config.embedding_backend == "lexical_fallback":
        return TfIdfLexicalFallbackProvider()
    return NullEmbeddingProvider()


class MatchingEngine:
    """Orchestrates C2 semantic, C3/ESCO skills, experience, and mandatory matching."""

    def __init__(
        self,
        config: MatchingConfig | None = None,
        esco_repo: EscoRepository | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        skills_matcher: SkillsMatcher | None = None,
        experience_matcher: ExperienceMatcher | None = None,
        mandatory_matcher: MandatoryRequirementsMatcher | None = None,
    ) -> None:
        self.config = config or MatchingConfig()
        self.skills_matcher = skills_matcher or SkillsMatcher(
            esco_repo=esco_repo,
            related_skill_credit=self.config.related_skill_credit,
            max_extracted_skills=self.config.max_skills_extracted_from_text,
        )
        self.experience_matcher = experience_matcher or ExperienceMatcher()
        self.mandatory_matcher = mandatory_matcher or MandatoryRequirementsMatcher(
            enforce_hard_rejection=self.config.enforce_hard_rejection
        )
        self.embedding_provider = _resolve_embedding_provider(
            self.config, embedding_provider
        )

    def prepare_job(self, job: JobOfferProfile | Mapping[str, Any]) -> PreparedJobContext:
        """Extract job skills and mandatory sections once for reuse across candidates."""
        job_profile = coerce_job_profile(job)
        warnings: list[str] = []

        extracted_mand_skills: list[str] = []
        extracted_opt_skills: list[str] = []
        mand_norm_set: set[str] = set()

        if not job_profile.required_skills and not job_profile.optional_skills and job_profile.job_description:
            mand_section, opt_section = extract_mandatory_text_section(job_profile.job_description)
            if mand_section:
                extracted_mand_skills = self.skills_matcher.esco_repo.extract_skills_from_text(
                    mand_section, max_skills=self.config.max_skills_extracted_from_text
                )
                mand_norm_set = {normalize_skill_text(s) for s in extracted_mand_skills}
            if opt_section:
                extracted_opt_skills = [
                    s
                    for s in self.skills_matcher.esco_repo.extract_skills_from_text(
                        opt_section, max_skills=self.config.max_skills_extracted_from_text
                    )
                    if normalize_skill_text(s) not in mand_norm_set
                ]

        req_skills, opt_skills, source, skill_warnings = self.skills_matcher.extract_job_skills(
            job_profile, mandatory_skill_labels=mand_norm_set or None
        )
        warnings.extend(skill_warnings)

        return PreparedJobContext(
            job=job_profile,
            required_skills=req_skills,
            optional_skills=opt_skills,
            skills_source=source,
            extracted_mandatory_skills=extracted_mand_skills,
            extracted_optional_skills=extracted_opt_skills,
            extraction_warnings=warnings,
        )

    def _assemble_result(
        self,
        cand_profile: CandidateProfile,
        job_ctx: PreparedJobContext,
        semantic_res: SemanticSimilarityResult,
    ) -> MatchResult:
        warnings: list[str] = list(job_ctx.extraction_warnings)
        warnings.extend(semantic_res.warnings)

        skills_res = self.skills_matcher.match(
            candidate=cand_profile,
            job=job_ctx.job,
            precomputed_job_skills=(
                job_ctx.required_skills,
                job_ctx.optional_skills,
                job_ctx.skills_source,
            ),
        )
        warnings.extend(skills_res.warnings)

        experience_res = self.experience_matcher.match(cand_profile, job_ctx.job)
        warnings.extend(experience_res.warnings)

        mandatory_res = self.mandatory_matcher.match(
            candidate=cand_profile,
            job=job_ctx.job,
            skills_result=skills_res,
            extracted_mandatory_skills=job_ctx.extracted_mandatory_skills,
            extracted_optional_skills=job_ctx.extracted_optional_skills,
        )
        warnings.extend(mandatory_res.warnings)

        final_score, breakdown, scoring_warnings = compute_weighted_score(
            semantic_res=semantic_res,
            skills_res=skills_res,
            experience_res=experience_res,
            mandatory_res=mandatory_res,
            config=self.config,
        )
        warnings.extend(scoring_warnings)

        explanation = build_explanation(
            final_score=final_score,
            semantic_res=semantic_res,
            skills_res=skills_res,
            experience_res=experience_res,
            mandatory_res=mandatory_res,
            breakdown=breakdown,
        )

        return MatchResult(
            candidate_id=cand_profile.candidate_id,
            job_id=job_ctx.job.job_id,
            final_score=final_score,
            semantic_cosine_raw=semantic_res.semantic_cosine_raw,
            semantic_score=semantic_res.semantic_score,
            semantic_calibration_mode=semantic_res.calibration_mode,
            semantic_provider_name=semantic_res.provider_name,
            lexical_fallback_score=semantic_res.lexical_fallback_score,
            semantic_method=semantic_res.method,
            skills_score=skills_res.score,
            experience_score=experience_res.score,
            mandatory_requirements_score=mandatory_res.score,
            matched_skills=skills_res.matched_skills,
            missing_skills=skills_res.missing_skills,
            to_verify_skills=skills_res.to_verify_skills,
            unmet_mandatory_requirements=mandatory_res.unmet_mandatory_requirements,
            to_verify_mandatory_requirements=mandatory_res.to_verify_requirements,
            hard_rejected=mandatory_res.hard_rejected,
            hard_rejection_reasons=mandatory_res.hard_rejection_reasons,
            explanation=explanation,
            warnings=_dedupe_warnings(warnings),
            scoring_breakdown=breakdown,
            experience_details=experience_res,
            experience_is_estimated=experience_res.is_estimated,
            internships_count=experience_res.internships_count,
            candidate_is_synthetic=cand_profile.is_synthetic,
            candidate_source_id=cand_profile.source_id,
            candidate_analysis_version=cand_profile.analysis_version,
            formula_version=FORMULA_VERSION,
        )

    def match(
        self,
        candidate: CandidateProfile | Mapping[str, Any],
        job: JobOfferProfile | Mapping[str, Any],
        prepared_job: PreparedJobContext | None = None,
    ) -> MatchResult:
        """Compare a single candidate against a single job offer."""
        cand_profile = coerce_candidate_profile(candidate)
        job_ctx = prepared_job if prepared_job is not None else self.prepare_job(job)
        semantic_res = self.embedding_provider.compute_similarity(cand_profile, job_ctx.job)
        return self._assemble_result(cand_profile, job_ctx, semantic_res)

    def match_batch(
        self,
        candidates: Sequence[CandidateProfile | Mapping[str, Any]],
        job: JobOfferProfile | Mapping[str, Any],
    ) -> list[MatchResult]:
        """Match one job against many candidates efficiently with embedding caching."""
        if not candidates:
            return []
        job_ctx = self.prepare_job(job)
        cand_profiles = [coerce_candidate_profile(c) for c in candidates]
        semantic_results = self.embedding_provider.compute_batch_similarity(
            cand_profiles, job_ctx.job
        )
        return [
            self._assemble_result(cand, job_ctx, sem_res)
            for cand, sem_res in zip(cand_profiles, semantic_results, strict=True)
        ]


def match_candidate(
    candidate: CandidateProfile | Mapping[str, Any],
    job: JobOfferProfile | Mapping[str, Any],
    *,
    config: MatchingConfig | None = None,
    esco_repo: EscoRepository | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    skills_matcher: SkillsMatcher | None = None,
    experience_matcher: ExperienceMatcher | None = None,
    mandatory_matcher: MandatoryRequirementsMatcher | None = None,
) -> MatchResult:
    """Public Module 4 API: compare a candidate profile against a job offer.

    By default uses C2's shared E5 engine (`get_shared_embedding_engine()`) and
    supports C3 enriched candidate profiles, PostgreSQL rows, synthetic Parquet
    rows, and structured Pydantic models.
    """
    engine = MatchingEngine(
        config=config,
        esco_repo=esco_repo,
        embedding_provider=embedding_provider,
        skills_matcher=skills_matcher,
        experience_matcher=experience_matcher,
        mandatory_matcher=mandatory_matcher,
    )
    return engine.match(candidate, job)
