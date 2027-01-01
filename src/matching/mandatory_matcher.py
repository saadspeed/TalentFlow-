"""Mandatory requirements evaluator for Module 4.

Design principles:
- Never invent structured mandatory requirements when they are absent.
- Clearly distinguish structured hard rules (`hard_requirements`) from soft
  scoring penalties (`mandatory_requirements`, `required_skills`).
- Never automatically reject a candidate because a field is missing or extracted
  with uncertainty (`to_verify`).
"""

from __future__ import annotations

import re

from src.matching.esco_repository import normalize_skill_text
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    MandatoryRequirementsResult,
    SkillsMatchResult,
)

_MANDATORY_SECTION_RE = re.compile(
    r"(?:minimum qualifications|required qualifications|mandatory requirements|must have|requirements)\s*[:\n](.+?)(?=(?:preferred qualifications|nice to have|bonus|benefits|about us|responsibilities)\s*[:\n]|\Z)",
    re.I | re.S,
)
_OPTIONAL_SECTION_RE = re.compile(
    r"(?:preferred qualifications|nice to have|bonus qualifications|optional)\s*[:\n](.+?)(?=(?:minimum qualifications|required qualifications|benefits|about us|responsibilities)\s*[:\n]|\Z)",
    re.I | re.S,
)

_DEGREE_RANK = {
    "phd": 4,
    "doctorate": 4,
    "master": 3,
    "msc": 3,
    "bac+5": 3,
    "mba": 3,
    "bachelor": 2,
    "bsc": 2,
    "bac+3": 2,
    "associate": 1,
    "diploma": 1,
}


def _parse_degree_rank(text: str | None) -> int | None:
    if not text:
        return None
    low = text.casefold()
    for token, rank in _DEGREE_RANK.items():
        if token in low:
            return rank
    return None


def extract_mandatory_text_section(description: str) -> tuple[str | None, str | None]:
    """Cautiously locate explicit mandatory and optional sections in job descriptions."""
    if not description:
        return None, None
    mand_match = _MANDATORY_SECTION_RE.search(description)
    opt_match = _OPTIONAL_SECTION_RE.search(description)
    return (
        mand_match.group(1).strip() if mand_match else None,
        opt_match.group(1).strip() if opt_match else None,
    )


class MandatoryRequirementsMatcher:
    """Evaluate mandatory requirements separately from optional/preferred skills."""

    def __init__(self, enforce_hard_rejection: bool = False) -> None:
        self.enforce_hard_rejection = enforce_hard_rejection

    def _requirement_satisfied(
        self,
        requirement: str,
        candidate: CandidateProfile,
        skills_result: SkillsMatchResult | None,
    ) -> tuple[bool, bool]:
        """Return (is_satisfied, is_verifiable) for a textual mandatory requirement."""
        req_norm = normalize_skill_text(requirement)
        if not req_norm:
            return True, True

        # Check education requirement phrasing if explicitly mentioned
        req_degree = _parse_degree_rank(req_norm)
        if req_degree is not None:
            edu_text = " ".join(candidate.education_items) if candidate.education_items else candidate.education
            cand_degree = _parse_degree_rank(edu_text) or _parse_degree_rank(candidate.resume_text)
            if cand_degree is None:
                return False, False
            return cand_degree >= req_degree, True

        # Check matched skills first (exact/alias satisfy; related does not satisfy mandatory strictly)
        if skills_result is not None:
            for matched in skills_result.matched_skills:
                if matched.match_type.value in ("exact", "alias"):
                    candidates_to_check = {
                        normalize_skill_text(matched.job_skill),
                        normalize_skill_text(matched.candidate_skill),
                        normalize_skill_text(matched.canonical_label or ""),
                    }
                    if req_norm in candidates_to_check:
                        return True, True

            # If flagged to_verify due to extraction uncertainty, do not report as proven missing.
            to_verify_norms = {normalize_skill_text(s) for s in skills_result.to_verify_skills}
            if req_norm in to_verify_norms:
                return False, False

        # Fallback token check against candidate profile text (for non-ESCO structured requirements)
        cand_text_norm = normalize_skill_text(candidate.build_profile_text())
        if not cand_text_norm:
            return False, False
        pattern = re.compile(rf"(?<!\w){re.escape(req_norm)}(?!\w)")
        if pattern.search(cand_text_norm):
            return True, True

        # Automated C3/extracted profiles without confirmed structured negation -> unverifiable
        if (
            skills_result is not None
            and (
                skills_result.candidate_skills_source == "c3_enriched"
                or skills_result.candidate_skills_source.startswith("esco_text_extraction:")
            )
        ):
            return False, False
        return False, True

    def match(
        self,
        candidate: CandidateProfile,
        job: JobOfferProfile,
        skills_result: SkillsMatchResult | None = None,
        extracted_mandatory_skills: list[str] | None = None,
        extracted_optional_skills: list[str] | None = None,
    ) -> MandatoryRequirementsResult:
        warnings: list[str] = []
        mandatory_items: list[str] = []
        optional_items: list[str] = list(job.optional_skills)
        source = "none"

        if job.mandatory_requirements:
            mandatory_items = list(job.mandatory_requirements)
            source = "structured_mandatory_requirements"
        elif job.required_skills:
            mandatory_items = list(job.required_skills)
            source = "structured_required_skills"
        elif extracted_mandatory_skills:
            mandatory_items = list(extracted_mandatory_skills)
            optional_items = list(extracted_optional_skills or [])
            source = "text_section_mandatory"
        else:
            if not job.education_required and not job.hard_requirements:
                warnings.append(
                    "No explicit mandatory requirements found; mandatory_requirements_score "
                    "is unavailable (no requirements invented)."
                )
                return MandatoryRequirementsResult(
                    score=None,
                    status=ComponentStatus.UNAVAILABLE,
                    requirements_source="none",
                    optional_skills=optional_items,
                    warnings=warnings,
                )

        if job.education_required and job.education_required not in mandatory_items:
            mandatory_items.append(job.education_required)
            if source == "none":
                source = "structured_education"

        # Deduplicate while preserving order
        deduped: list[str] = []
        seen: set[str] = set()
        for item in mandatory_items:
            key = normalize_skill_text(item)
            if key and key not in seen:
                seen.add(key)
                deduped.append(item)
        mandatory_items = deduped

        satisfied: list[str] = []
        unmet: list[str] = []
        to_verify: list[str] = []

        for req in mandatory_items:
            ok, verifiable = self._requirement_satisfied(req, candidate, skills_result)
            if ok:
                satisfied.append(req)
            elif not verifiable:
                to_verify.append(req)
                warnings.append(
                    f"Mandatory requirement '{req}' could not be confirmed absent; marked 'to_verify'."
                )
            else:
                unmet.append(req)

        # Hard rejection check — ONLY for explicitly listed hard_requirements,
        # ONLY when enforce_hard_rejection=True, AND ONLY when verifiably unmet.
        hard_rejected = False
        hard_reasons: list[str] = []
        if job.hard_requirements and self.enforce_hard_rejection:
            for hard_req in job.hard_requirements:
                ok, verifiable = self._requirement_satisfied(hard_req, candidate, skills_result)
                if not ok and verifiable:
                    hard_rejected = True
                    hard_reasons.append(f"Unmet hard requirement: {hard_req}")
                elif not ok and not verifiable:
                    warnings.append(
                        f"Hard requirement '{hard_req}' was not auto-rejected because candidate data is missing or extracted with uncertainty."
                    )

        if not mandatory_items:
            score = None
            status = ComponentStatus.UNAVAILABLE
        else:
            score = round((len(satisfied) / len(mandatory_items)) * 100.0, 2)
            status = ComponentStatus.AVAILABLE

        return MandatoryRequirementsResult(
            score=score,
            status=status,
            requirements_source=source,
            mandatory_skills=mandatory_items,
            optional_skills=optional_items,
            satisfied_requirements=satisfied,
            unmet_mandatory_requirements=unmet,
            to_verify_requirements=to_verify,
            hard_rejected=hard_rejected,
            hard_rejection_reasons=hard_reasons,
            warnings=warnings,
        )
