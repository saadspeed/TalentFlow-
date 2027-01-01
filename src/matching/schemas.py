"""Internal Pydantic schemas for Module 4 (Candidate-Job Matching).

Aligned with:
- C2 shared E5 embedding engine (`src.search.get_shared_embedding_engine`)
- C3 enriched candidate contract (`docs/cv_analysis/CONTRAT_JSON.md`)
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class MatchType(str, Enum):
    """Classification of how a candidate skill matched a job skill."""

    EXACT = "exact"
    ALIAS = "alias"
    RELATED = "related"


class SkillStatus(str, Enum):
    """Classification of a job skill evaluation against a candidate."""

    MATCHED = "matched"
    MISSING = "missing"
    TO_VERIFY = "to_verify"


class ComponentStatus(str, Enum):
    """Availability status of a scoring component."""

    AVAILABLE = "available"
    FALLBACK = "fallback"
    UNAVAILABLE = "unavailable"


class SeniorityLevel(str, Enum):
    """Normalized ordinal seniority tiers."""

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"


class C3SkillDetail(BaseModel):
    """Single skill entry from C3 `candidates_enriched.json` (`skill_details`)."""

    name: str
    skill_id: str | None = None
    esco_label: str | None = None


class ScoringWeights(BaseModel):
    """Configurable provisional weights for the matching formula.

    NOTE: These default weights (0.40 / 0.30 / 0.20 / 0.10) are initial
    hypotheses and have NOT yet been calibrated against labeled recruitment data.
    """

    semantic: float = Field(default=0.40, ge=0.0)
    skills: float = Field(default=0.30, ge=0.0)
    experience: float = Field(default=0.20, ge=0.0)
    mandatory_requirements: float = Field(default=0.10, ge=0.0)

    def as_dict(self) -> dict[str, float]:
        return {
            "semantic": self.semantic,
            "skills": self.skills,
            "experience": self.experience,
            "mandatory_requirements": self.mandatory_requirements,
        }

    def total(self) -> float:
        return (
            self.semantic
            + self.skills
            + self.experience
            + self.mandatory_requirements
        )

    def normalized(self) -> dict[str, float]:
        total = self.total()
        if total <= 0:
            raise ValueError("At least one scoring weight must be greater than 0.")
        return {k: v / total for k, v in self.as_dict().items()}


class MatchingConfig(BaseModel):
    """Runtime configuration controlling matching, C2 E5 embeddings, and scoring."""

    weights: ScoringWeights = Field(default_factory=ScoringWeights)
    embedding_backend: Literal["c2_e5", "lexical_fallback", "none"] = Field(
        default="c2_e5",
        description=(
            "Semantic backend selection: 'c2_e5' (default, shared C2 multilingual-e5-base "
            "engine), 'lexical_fallback' (explicit non-semantic TF-IDF), or 'none'."
        ),
    )
    semantic_score_mode: Literal["raw_cosine_0_100", "linear_calibrated", "none"] = Field(
        default="raw_cosine_0_100",
        description=(
            "How `semantic_cosine_raw` maps into the weighted scoring slot. "
            "'raw_cosine_0_100' preserves legacy formula compatibility (clamped cos * 100, "
            "NOT a calibrated compatibility percentage). 'linear_calibrated' requires explicit "
            "`semantic_calibration_min` and `semantic_calibration_max`. 'none' keeps "
            "`semantic_cosine_raw` as reference metadata and excludes semantic from total score."
        ),
    )
    semantic_calibration_min: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional lower cosine bound used ONLY when semantic_score_mode='linear_calibrated'.",
    )
    semantic_calibration_max: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional upper cosine bound used ONLY when semantic_score_mode='linear_calibrated'.",
    )
    allow_lexical_fallback: bool = Field(
        default=True,
        description=(
            "Legacy flag respected when using TfIdfLexicalFallbackProvider explicitly "
            "or embedding_backend='lexical_fallback'. Never reported as semantic_score."
        ),
    )
    use_lexical_fallback_in_total: bool = Field(
        default=True,
        description=(
            "If True and lexical fallback provider is active, substitute the clearly "
            "labeled lexical fallback into the semantic weight slot with a warning. "
            "If False, exclude the semantic slot and renormalize remaining weights."
        ),
    )
    related_skill_credit: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Partial credit assigned to ESCO-related (non-exact) skill matches.",
    )
    enforce_hard_rejection: bool = Field(
        default=False,
        description=(
            "If True, unmet explicitly-structured mandatory requirements trigger "
            "hard_rejected=True. Missing or unverified fields never trigger hard rejection."
        ),
    )
    max_skills_extracted_from_text: int = Field(default=60, ge=1, le=500)


class CandidateProfile(BaseModel):
    """Internal candidate representation shared across Modules 4 and 5."""

    candidate_id: str = Field(..., min_length=1)
    source_id: str | None = Field(
        default=None,
        description="Original identifier in the source dataset (e.g., resume_id or source_id).",
    )
    source_dataset: str | None = Field(default=None)
    is_synthetic: bool = Field(
        default=False,
        description="True when converted from synthetic_candidates_clean.parquet.",
    )
    category: str | None = None
    role: str | None = None
    seniority: str | None = None
    years_experience: float | None = Field(
        default=None,
        ge=0.0,
        description="Professional years of experience (internships excluded). None means unknown, NOT 0.",
    )
    experience_is_estimated: bool = Field(
        default=False,
        description="True when C3 estimated duration using a reference date for 'present'.",
    )
    experience_reference_date: str | None = Field(
        default=None,
        description="YYYY-MM reference date used by C3 when experience_is_estimated is True.",
    )
    internships: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Internships kept strictly separate from professional experience.",
    )
    industry: str | None = None
    education: str | None = None
    education_items: list[str] = Field(
        default_factory=list,
        description="Structured list of diplomas from C3 (`education`).",
    )
    job_titles: list[str] = Field(
        default_factory=list,
        description="Structured list of job titles from C3 (`job_titles`).",
    )
    skills: list[str] = Field(default_factory=list)
    esco_skill_ids: list[str] = Field(
        default_factory=list,
        description="Deduplicated ESCO UUIDs from C3 (`esco_skill_ids`).",
    )
    skill_details: list[C3SkillDetail] = Field(
        default_factory=list,
        description="Authoritative skill entries from C3 (`skill_details`).",
    )
    analysis_version: str | None = Field(
        default=None,
        description="C3 analysis version string (e.g., 'c3-rules-5+f7303d1580a2').",
    )
    skills_extraction_origin: str | None = Field(
        default=None,
        description="Origin tag for skills ('c3_enriched', 'structured', etc.).",
    )
    summary: str | None = None
    experience_bullets: list[str] = Field(default_factory=list)
    resume_text: str | None = None
    embedding: list[float] | None = Field(
        default=None,
        description="Optional precomputed embedding vector from Team Member 2.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _accept_c3_education_list(cls, data: Any) -> Any:
        """Accept raw C3 JSON where `education` is a list of strings."""
        if not isinstance(data, dict):
            return data
        raw_edu = data.get("education")
        if isinstance(raw_edu, list):
            updated = dict(data)
            items = [str(item).strip() for item in raw_edu if item is not None and str(item).strip()]
            updated.setdefault("education_items", items)
            updated["education"] = " | ".join(items) if items else None
            return updated
        return data

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _strip_candidate_id(cls, value: Any) -> str:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError("candidate_id must be a non-empty string.")
        return text

    def build_profile_text(self) -> str:
        """Assemble the richest available text representation for encoding & matching."""
        if self.resume_text and self.resume_text.strip():
            return self.resume_text.strip()

        parts: list[str] = []
        if self.role:
            parts.append(self.role)
        elif self.job_titles:
            parts.append("Roles: " + ", ".join(self.job_titles))
        if self.category:
            parts.append(f"Category: {self.category}")
        if self.seniority:
            parts.append(f"Seniority: {self.seniority}")
        if self.years_experience is not None:
            est = " (estimated)" if self.experience_is_estimated else ""
            parts.append(f"Experience: {self.years_experience:g} years{est}")
        if self.job_titles and self.role:
            parts.append("Previous roles: " + ", ".join(self.job_titles))
        if self.industry:
            parts.append(f"Industry: {self.industry}")
        if self.education_items:
            parts.append("Education: " + "; ".join(self.education_items))
        elif self.education:
            parts.append(f"Education: {self.education}")
        if self.summary:
            parts.append(self.summary)
        if self.skills:
            parts.append("Skills: " + ", ".join(self.skills))
        if self.experience_bullets:
            parts.append(" ".join(self.experience_bullets))
        return "\n".join(p.strip() for p in parts if p and p.strip())


class JobOfferProfile(BaseModel):
    """Internal job offer representation shared across Modules 4 and 5."""

    job_id: str = Field(..., min_length=1)
    job_title: str = Field(..., min_length=1)
    company_name: str | None = None
    job_description: str = ""
    required_skills: list[str] = Field(
        default_factory=list,
        description="Explicitly structured required/essential skills if available.",
    )
    optional_skills: list[str] = Field(
        default_factory=list,
        description="Explicitly structured preferred/optional skills if available.",
    )
    mandatory_requirements: list[str] = Field(
        default_factory=list,
        description="Explicitly structured mandatory requirements (hard or soft).",
    )
    hard_requirements: list[str] = Field(
        default_factory=list,
        description="Optional structured non-negotiable rules checked only when present.",
    )
    min_years_experience: float | None = Field(default=None, ge=0.0)
    max_years_experience: float | None = Field(default=None, ge=0.0)
    seniority: str | None = None
    education_required: str | None = None
    embedding: list[float] | None = Field(
        default=None,
        description="Optional precomputed embedding vector from Team Member 2.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("job_id", "job_title", mode="before")
    @classmethod
    def _strip_required(cls, value: Any) -> str:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError("Field must be a non-empty string.")
        return text

    def build_job_text(self) -> str:
        """Assemble the richest available text representation for encoding & matching."""
        parts: list[str] = [self.job_title]
        if self.company_name:
            parts.append(self.company_name)
        if self.seniority:
            parts.append(f"Seniority: {self.seniority}")
        if self.min_years_experience is not None:
            parts.append(f"Minimum experience: {self.min_years_experience:g} years")
        if self.required_skills:
            parts.append("Required skills: " + ", ".join(self.required_skills))
        if self.optional_skills:
            parts.append("Optional skills: " + ", ".join(self.optional_skills))
        if self.mandatory_requirements:
            parts.append("Mandatory requirements: " + "; ".join(self.mandatory_requirements))
        if self.job_description:
            parts.append(self.job_description)
        return "\n".join(p.strip() for p in parts if p and p.strip())


class SkillMatchDetail(BaseModel):
    """Detailed representation of a matched skill."""

    job_skill: str
    candidate_skill: str
    canonical_label: str | None = None
    esco_skill_id: str | None = None
    match_type: MatchType
    credit: float = Field(..., ge=0.0, le=1.0)
    is_mandatory: bool = False
    relation_reason: str | None = None


class SkillsMatchResult(BaseModel):
    """Output produced by the ESCO/C3-aware skills matcher."""

    score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: ComponentStatus
    matched_skills: list[SkillMatchDetail] = Field(default_factory=list)
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Skills confirmed absent against a complete structured skill list.",
    )
    to_verify_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Skills not found in an automatically extracted profile (C3 or text extraction); "
            "marked 'to_verify' ('à vérifier') instead of proven missing."
        ),
    )
    job_skills_source: str = "none"
    candidate_skills_source: str = "none"
    exact_matches_count: int = 0
    alias_matches_count: int = 0
    related_matches_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class ExperienceMatchResult(BaseModel):
    """Output produced by the experience compatibility matcher."""

    score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: ComponentStatus
    candidate_years: float | None = None
    required_min_years: float | None = None
    required_max_years: float | None = None
    candidate_seniority: SeniorityLevel | None = None
    required_seniority: SeniorityLevel | None = None
    years_score: float | None = Field(default=None, ge=0.0, le=100.0)
    seniority_score: float | None = Field(default=None, ge=0.0, le=100.0)
    is_estimated: bool = False
    reference_date: str | None = None
    internships_count: int = 0
    explanation: str = ""
    warnings: list[str] = Field(default_factory=list)


class MandatoryRequirementsResult(BaseModel):
    """Output produced by the mandatory requirements evaluator."""

    score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: ComponentStatus
    requirements_source: str = "none"
    mandatory_skills: list[str] = Field(default_factory=list)
    optional_skills: list[str] = Field(default_factory=list)
    satisfied_requirements: list[str] = Field(default_factory=list)
    unmet_mandatory_requirements: list[str] = Field(default_factory=list)
    to_verify_requirements: list[str] = Field(
        default_factory=list,
        description="Mandatory requirements that cannot be confirmed absent due to extraction uncertainty.",
    )
    hard_rejected: bool = False
    hard_rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SemanticSimilarityResult(BaseModel):
    """Output produced by an embedding provider or fallback strategy."""

    semantic_cosine_raw: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Exact unscaled cosine similarity from a real semantic encoder (reference measurement).",
    )
    semantic_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description=(
            "Semantic score mapped to [0, 100] when enabled by `semantic_score_mode`. "
            "Populated ONLY from a real semantic embedding provider (never lexical fallback)."
        ),
    )
    lexical_fallback_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Populated ONLY when using the lexical TF-IDF fallback strategy.",
    )
    status: ComponentStatus
    method: str = "unavailable"
    calibration_mode: str = "none"
    provider_name: str = "none"
    model_name: str | None = None
    is_semantic: bool = False
    cosine_similarity: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ComponentBreakdown(BaseModel):
    """Transparent scoring metadata for a single formula dimension."""

    score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: ComponentStatus
    configured_weight: float = Field(..., ge=0.0)
    effective_weight: float = Field(..., ge=0.0)
    contribution: float | None = None
    is_fallback: bool = False
    method: str | None = None


class MatchResult(BaseModel):
    """Complete structured output returned by match_candidate(candidate, job)."""

    candidate_id: str
    job_id: str
    final_score: float | None = Field(default=None, ge=0.0, le=100.0)
    semantic_cosine_raw: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Raw unscaled cosine similarity from the C2 E5 encoder (reference measurement).",
    )
    semantic_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Semantic score (0-100) per semantic_score_mode, or None when unavailable/uncalibrated.",
    )
    semantic_calibration_mode: str = "none"
    semantic_provider_name: str = "none"
    lexical_fallback_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Clearly labeled lexical TF-IDF fallback score (0-100) if used.",
    )
    semantic_method: str = "unavailable"
    skills_score: float | None = Field(default=None, ge=0.0, le=100.0)
    experience_score: float | None = Field(default=None, ge=0.0, le=100.0)
    mandatory_requirements_score: float | None = Field(default=None, ge=0.0, le=100.0)
    matched_skills: list[SkillMatchDetail] = Field(default_factory=list)
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Confirmed missing skills (structured profiles only).",
    )
    to_verify_skills: list[str] = Field(
        default_factory=list,
        description="Unmatched skills to verify ('à vérifier') when extraction uncertainty applies.",
    )
    unmet_mandatory_requirements: list[str] = Field(default_factory=list)
    to_verify_mandatory_requirements: list[str] = Field(default_factory=list)
    hard_rejected: bool = False
    hard_rejection_reasons: list[str] = Field(default_factory=list)
    explanation: str = ""
    warnings: list[str] = Field(default_factory=list)
    scoring_breakdown: dict[str, ComponentBreakdown] = Field(default_factory=dict)
    experience_details: ExperienceMatchResult | None = None
    experience_is_estimated: bool = False
    internships_count: int = 0
    candidate_is_synthetic: bool = False
    candidate_source_id: str | None = None
    candidate_analysis_version: str | None = None
    formula_version: str = "provisional-v1"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
