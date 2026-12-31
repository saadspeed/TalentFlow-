"""Configurable provisional scoring model for Module 4.

Provisional formula (initial hypothesis, NOT empirically optimized):

    Final Score =
        0.40 * Semantic Similarity +
        0.30 * Skills Compatibility +
        0.20 * Experience Compatibility +
        0.10 * Mandatory Requirements Compatibility

All subscores are normalized to [0, 100]. When one or more dimensions are
unavailable (or `semantic_score_mode='none'`), weights are transparently
renormalized across available dimensions so missing data never silently becomes
0 or 100.
"""

from __future__ import annotations

from src.matching.schemas import (
    ComponentBreakdown,
    ComponentStatus,
    ExperienceMatchResult,
    MandatoryRequirementsResult,
    MatchingConfig,
    SemanticSimilarityResult,
    SkillsMatchResult,
)

FORMULA_VERSION = "provisional-v1"


def compute_weighted_score(
    semantic_res: SemanticSimilarityResult,
    skills_res: SkillsMatchResult,
    experience_res: ExperienceMatchResult,
    mandatory_res: MandatoryRequirementsResult,
    config: MatchingConfig,
) -> tuple[float | None, dict[str, ComponentBreakdown], list[str]]:
    """Aggregate normalized subscores deterministically with transparent weights."""
    warnings: list[str] = []
    configured = config.weights.normalized()

    sem_slot_score: float | None = None
    sem_slot_status = semantic_res.status
    sem_slot_fallback = False
    sem_slot_method = semantic_res.method

    if semantic_res.semantic_score is not None:
        sem_slot_score = semantic_res.semantic_score
        sem_slot_status = ComponentStatus.AVAILABLE
        sem_slot_fallback = False
    elif (
        semantic_res.lexical_fallback_score is not None
        and config.allow_lexical_fallback
        and config.use_lexical_fallback_in_total
    ):
        sem_slot_score = semantic_res.lexical_fallback_score
        sem_slot_status = ComponentStatus.FALLBACK
        sem_slot_fallback = True
    else:
        sem_slot_score = None
        sem_slot_status = ComponentStatus.UNAVAILABLE
        sem_slot_fallback = False

    candidates: dict[str, tuple[float | None, ComponentStatus, bool, str | None]] = {
        "semantic": (sem_slot_score, sem_slot_status, sem_slot_fallback, sem_slot_method),
        "skills": (skills_res.score, skills_res.status, False, skills_res.job_skills_source),
        "experience": (experience_res.score, experience_res.status, False, "years_and_seniority"),
        "mandatory_requirements": (
            mandatory_res.score,
            mandatory_res.status,
            False,
            mandatory_res.requirements_source,
        ),
    }

    available_weight_sum = sum(
        configured[name]
        for name, (score, _, _, _) in candidates.items()
        if score is not None and configured[name] > 0
    )

    breakdown: dict[str, ComponentBreakdown] = {}
    missing_names: list[str] = []

    if available_weight_sum <= 0.0:
        for name, (score, status, is_fb, method) in candidates.items():
            breakdown[name] = ComponentBreakdown(
                score=score,
                status=status,
                configured_weight=round(configured[name], 4),
                effective_weight=0.0,
                contribution=None,
                is_fallback=is_fb,
                method=method,
            )
            if score is None:
                missing_names.append(name)
        warnings.append(
            "All scoring dimensions are unavailable; final_score could not be computed."
        )
        return None, breakdown, warnings

    total = 0.0
    for name, (score, status, is_fb, method) in candidates.items():
        cfg_w = configured[name]
        if score is None or cfg_w <= 0:
            if score is None:
                missing_names.append(name)
            breakdown[name] = ComponentBreakdown(
                score=score,
                status=status,
                configured_weight=round(cfg_w, 4),
                effective_weight=0.0,
                contribution=None,
                is_fallback=is_fb,
                method=method,
            )
            continue

        eff_w = cfg_w / available_weight_sum
        contribution = round(score * eff_w, 4)
        total += score * eff_w
        breakdown[name] = ComponentBreakdown(
            score=round(score, 2),
            status=status,
            configured_weight=round(cfg_w, 4),
            effective_weight=round(eff_w, 4),
            contribution=contribution,
            is_fallback=is_fb,
            method=method,
        )

    if missing_names:
        warnings.append(
            "Weights were transparently renormalized over available components; "
            f"unavailable component(s): {', '.join(missing_names)}."
        )

    final_score = round(max(0.0, min(100.0, total)), 2)
    return final_score, breakdown, warnings


def build_explanation(
    final_score: float | None,
    semantic_res: SemanticSimilarityResult,
    skills_res: SkillsMatchResult,
    experience_res: ExperienceMatchResult,
    mandatory_res: MandatoryRequirementsResult,
    breakdown: dict[str, ComponentBreakdown],
) -> str:
    """Build a concise, human-readable, transparent matching explanation."""
    parts: list[str] = []

    if final_score is not None:
        parts.append(f"Overall provisional score: {final_score:.2f}/100.")
    else:
        parts.append("Overall score could not be computed (no available components).")

    if semantic_res.semantic_cosine_raw is not None:
        model_label = semantic_res.model_name or "encoder"
        if semantic_res.semantic_score is not None:
            parts.append(
                f"Semantic ({model_label}): raw_cosine={semantic_res.semantic_cosine_raw:.4f}, "
                f"score={semantic_res.semantic_score:.1f}/100 (mode={semantic_res.calibration_mode})."
            )
        else:
            parts.append(
                f"Semantic ({model_label}): raw_cosine={semantic_res.semantic_cosine_raw:.4f} "
                "(excluded from weighted score)."
            )
    elif (
        semantic_res.lexical_fallback_score is not None
        and breakdown["semantic"].is_fallback
    ):
        parts.append(
            f"Lexical TF-IDF fallback similarity (non-semantic): "
            f"{semantic_res.lexical_fallback_score:.1f}/100."
        )
    else:
        parts.append("Semantic similarity unavailable.")

    if skills_res.score is not None:
        to_verify_note = (
            f", {len(skills_res.to_verify_skills)} to verify"
            if skills_res.to_verify_skills
            else ""
        )
        parts.append(
            f"Skills compatibility: {skills_res.score:.1f}/100 "
            f"({skills_res.exact_matches_count} exact, {skills_res.alias_matches_count} alias, "
            f"{skills_res.related_matches_count} related, {len(skills_res.missing_skills)} missing"
            f"{to_verify_note})."
        )
    else:
        parts.append("Skills compatibility unavailable (no job skills identified).")

    if experience_res.score is not None:
        parts.append(f"Experience: {experience_res.score:.1f}/100. {experience_res.explanation}")
    else:
        parts.append("Experience compatibility unavailable (no penalty applied).")

    if mandatory_res.score is not None:
        tv_note = (
            f", {len(mandatory_res.to_verify_requirements)} to verify"
            if mandatory_res.to_verify_requirements
            else ""
        )
        parts.append(
            f"Mandatory requirements: {mandatory_res.score:.1f}/100 "
            f"({len(mandatory_res.satisfied_requirements)} satisfied, "
            f"{len(mandatory_res.unmet_mandatory_requirements)} unmet{tv_note})."
        )
    else:
        parts.append("No explicit mandatory requirements specified.")

    if mandatory_res.hard_rejected:
        parts.append(
            "HARD REJECTION triggered: " + "; ".join(mandatory_res.hard_rejection_reasons)
        )

    return " ".join(parts)
