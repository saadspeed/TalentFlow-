"""Experience and seniority compatibility matcher for Module 4.

Follows C3 rules (`docs/cv_analysis/CONTRAT_JSON.md`):
- `years_experience = None` means UNKNOWN (never treated as 0).
- `experience_is_estimated = True` means duration is approximate (flagged clearly).
- `internships` remain separate and are NEVER summed into professional experience.
- Handles missing experience information safely without applying arbitrary penalties.
"""

from __future__ import annotations

import re

from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    ExperienceMatchResult,
    JobOfferProfile,
    SeniorityLevel,
)

_SENIORITY_RANK: dict[SeniorityLevel, int] = {
    SeniorityLevel.INTERN: 0,
    SeniorityLevel.JUNIOR: 1,
    SeniorityLevel.MID: 2,
    SeniorityLevel.SENIOR: 3,
    SeniorityLevel.LEAD: 4,
    SeniorityLevel.EXECUTIVE: 5,
}

_SENIORITY_PATTERNS: list[tuple[re.Pattern[str], SeniorityLevel]] = [
    (re.compile(r"\b(vp|vice president|chief|cxo|director|head of|executive)\b", re.I), SeniorityLevel.EXECUTIVE),
    (re.compile(r"\b(principal|staff|lead|architect|tech lead|team lead)\b", re.I), SeniorityLevel.LEAD),
    (re.compile(r"\b(senior|sr\.?|confirmed|confirm[eé]|expert)\b", re.I), SeniorityLevel.SENIOR),
    (re.compile(r"\b(mid[- ]?level|intermediate|interm[eé]diaire|mid)\b", re.I), SeniorityLevel.MID),
    (re.compile(r"\b(entry[- ]?level|junior|jr\.?|graduate|associate|new grad)\b", re.I), SeniorityLevel.JUNIOR),
    (re.compile(r"\b(intern|internship|stagiaire|stage|trainee|apprentice)\b", re.I), SeniorityLevel.INTERN),
]

_YEARS_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s*(?:-|to|–|à)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?|ans?)\b",
    re.I,
)
_YEARS_MIN_RE = re.compile(
    r"(?:minimum|at least|min\.?|au moins|more than|over)?\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?|ans?)\s*(?:of\s+)?(?:experience|d['’]exp[eé]rience)?",
    re.I,
)
_EXPLICIT_NO_EXP_RE = re.compile(
    r"\b(no prior (?:professional )?experience required|no experience required|0 years)\b",
    re.I,
)


def parse_seniority(value: str | None) -> SeniorityLevel | None:
    """Infer normalized SeniorityLevel from a label, job title, or short text."""
    if not value or not value.strip():
        return None
    for pattern, level in _SENIORITY_PATTERNS:
        if pattern.search(value):
            return level
    return None


def extract_years_experience(text: str | None) -> tuple[float | None, float | None]:
    """Extract (min_years, max_years) from text safely, returning (None, None) if absent."""
    if not text or not text.strip():
        return None, None
    if _EXPLICIT_NO_EXP_RE.search(text):
        return 0.0, None

    range_match = _YEARS_RANGE_RE.search(text)
    if range_match:
        low, high = float(range_match.group(1)), float(range_match.group(2))
        if low <= high <= 50:
            return low, high

    single_matches = []
    for match in _YEARS_MIN_RE.finditer(text):
        raw_context = match.group(0).lower()
        val = float(match.group(1))
        if val <= 40 and ("experience" in raw_context or "exp" in raw_context or "year" in raw_context or "yr" in raw_context or "an" in raw_context):
            single_matches.append(val)
    if single_matches:
        return min(single_matches), None
    return None, None


class ExperienceMatcher:
    """Compare candidate years of experience and seniority against job requirements."""

    def __init__(self, years_weight: float = 0.70, seniority_weight: float = 0.30) -> None:
        self.years_weight = years_weight
        self.seniority_weight = seniority_weight

    def resolve_candidate_experience(
        self, candidate: CandidateProfile
    ) -> tuple[float | None, SeniorityLevel | None]:
        # Trust C3 years_experience directly when profile originates from C3
        # (None means explicitly UNKNOWN, never fall back to brittle regex on C3 CV text).
        if candidate.skills_extraction_origin == "c3_enriched":
            years = candidate.years_experience
        else:
            years = candidate.years_experience
            if years is None and candidate.resume_text:
                min_y, _ = extract_years_experience(candidate.resume_text)
                years = min_y

        seniority = parse_seniority(candidate.seniority)
        if seniority is None:
            seniority = parse_seniority(candidate.role)
        if seniority is None and candidate.job_titles:
            seniority = parse_seniority(candidate.job_titles[0])
        return years, seniority

    def resolve_job_requirements(
        self, job: JobOfferProfile
    ) -> tuple[float | None, float | None, SeniorityLevel | None]:
        min_years = job.min_years_experience
        max_years = job.max_years_experience
        if min_years is None and job.job_description:
            extracted_min, extracted_max = extract_years_experience(job.job_description)
            min_years = extracted_min
            if max_years is None:
                max_years = extracted_max

        seniority = parse_seniority(job.seniority)
        if seniority is None:
            seniority = parse_seniority(job.job_title)
        if seniority is None and job.job_description:
            if _EXPLICIT_NO_EXP_RE.search(job.job_description):
                seniority = SeniorityLevel.JUNIOR
        return min_years, max_years, seniority

    def _score_years(
        self,
        cand_years: float,
        req_min: float,
        req_max: float | None = None,
    ) -> float:
        if req_min <= 0:
            return 100.0
        if cand_years >= req_min:
            if req_max is not None and cand_years > req_max + 5:
                return 90.0
            return 100.0
        return round(max(0.0, min(100.0, (cand_years / req_min) * 100.0)), 2)

    def _score_seniority(
        self, cand_level: SeniorityLevel, req_level: SeniorityLevel
    ) -> float:
        diff = _SENIORITY_RANK[cand_level] - _SENIORITY_RANK[req_level]
        if diff == 0 or diff == 1:
            return 100.0
        if diff >= 2:
            return 90.0
        if diff == -1:
            return 65.0
        if diff == -2:
            return 35.0
        return 15.0

    def match(
        self,
        candidate: CandidateProfile,
        job: JobOfferProfile,
    ) -> ExperienceMatchResult:
        warnings: list[str] = []
        cand_years, cand_seniority = self.resolve_candidate_experience(candidate)
        req_min, req_max, req_seniority = self.resolve_job_requirements(job)

        is_estimated = bool(candidate.experience_is_estimated)
        reference_date = candidate.experience_reference_date
        internships_count = len(candidate.internships)

        if is_estimated and cand_years is not None:
            ref_note = f" (reference date: {reference_date})" if reference_date else ""
            warnings.append(
                f"Candidate years_experience ({cand_years:g} yrs) is approximate/estimated by C3{ref_note}."
            )

        if internships_count > 0:
            warnings.append(
                f"{internships_count} internship(s) kept separate and excluded from professional years_experience."
            )

        years_score: float | None = None
        seniority_score: float | None = None

        if cand_years is not None and req_min is not None:
            years_score = self._score_years(cand_years, req_min, req_max)
        elif req_min is not None and cand_years is None:
            warnings.append(
                "Job specifies years of experience, but candidate years_experience is unknown (not treated as 0)."
            )
        elif cand_years is not None and req_min is None:
            warnings.append(
                "Job does not specify required years of experience; years comparison skipped."
            )

        if cand_seniority is not None and req_seniority is not None:
            seniority_score = self._score_seniority(cand_seniority, req_seniority)
        elif req_seniority is not None and cand_seniority is None:
            warnings.append(
                "Job implies a seniority level, but candidate seniority is unavailable."
            )

        est_suffix = " (estimated)" if is_estimated else ""
        intern_suffix = (
            f" [{internships_count} internship(s) excluded]"
            if internships_count > 0
            else ""
        )

        if years_score is not None and seniority_score is not None:
            total_w = self.years_weight + self.seniority_weight
            final = round(
                (years_score * self.years_weight + seniority_score * self.seniority_weight)
                / total_w,
                2,
            )
            status = ComponentStatus.AVAILABLE
            explanation = (
                f"Experience compatibility combines years ({cand_years:g}{est_suffix} vs min {req_min:g} yrs: "
                f"{years_score:.1f}/100) and seniority ({cand_seniority.value} vs "
                f"{req_seniority.value}: {seniority_score:.1f}/100).{intern_suffix}"
            )
        elif years_score is not None:
            final = years_score
            status = ComponentStatus.AVAILABLE
            explanation = (
                f"Candidate has {cand_years:g}{est_suffix} yrs vs job minimum {req_min:g} yrs "
                f"({years_score:.1f}/100).{intern_suffix}"
            )
        elif seniority_score is not None:
            final = seniority_score
            status = ComponentStatus.AVAILABLE
            explanation = (
                f"Seniority comparison only: candidate '{cand_seniority.value}' vs "
                f"job '{req_seniority.value}' ({seniority_score:.1f}/100).{intern_suffix}"
            )
        else:
            final = None
            status = ComponentStatus.UNAVAILABLE
            explanation = (
                "Insufficient experience/seniority information to score compatibility; "
                f"excluded from score without penalty.{intern_suffix}"
            )
            warnings.append(
                "experience_score is unavailable (no overlapping years or seniority data)."
            )

        return ExperienceMatchResult(
            score=final,
            status=status,
            candidate_years=cand_years,
            required_min_years=req_min,
            required_max_years=req_max,
            candidate_seniority=cand_seniority,
            required_seniority=req_seniority,
            years_score=years_score,
            seniority_score=seniority_score,
            is_estimated=is_estimated,
            reference_date=reference_date,
            internships_count=internships_count,
            explanation=explanation,
            warnings=warnings,
        )
