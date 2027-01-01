"""C3- and ESCO-aware skills compatibility matcher for Module 4.

Skill matching rules (aligned with `docs/cv_analysis/CONTRAT_JSON.md`):
- When C3 `skill_details` is present, it is authoritative (no re-extraction from raw text).
  - Non-null `skill_id` matches directly by canonical ESCO UUID (`esco:<skill_id>`).
  - Null `skill_id` matches by normalized skill name (`norm:<name>`).
- Two-pass matching avoids double-counting candidate skills across job skills:
  - Pass 1: exact & alias matches (credit = 1.0).
  - Pass 2: related ESCO matches using unconsumed candidate skills only (credit = 0.5).
- Unmatched job skills:
  - For complete explicit structured profiles -> `missing_skills` (confirmed missing).
  - For extraction-based profiles (C3 or ESCO text extraction) -> `to_verify_skills`
    ("à vérifier"), never silently claimed as proven absent.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

from src.matching.esco_repository import (
    EscoRepository,
    EscoSkill,
    get_default_esco_repository,
    normalize_skill_text,
)
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    MatchType,
    SkillMatchDetail,
    SkillsMatchResult,
)


@dataclass(frozen=True)
class _CanonicalSkill:
    raw_label: str
    normalized: str
    canonical_key: str
    canonical_label: str
    esco_skill: EscoSkill | None
    is_preferred: bool
    is_mandatory: bool = False


class SkillsMatcher:
    """Match candidate skills against job-required skills using C3 details & ESCO taxonomy."""

    def __init__(
        self,
        esco_repo: EscoRepository | None = None,
        related_skill_credit: float = 0.5,
        max_extracted_skills: int = 60,
    ) -> None:
        self.esco_repo = esco_repo if esco_repo is not None else get_default_esco_repository()
        self.related_skill_credit = related_skill_credit
        self.max_extracted_skills = max_extracted_skills
        self._text_extraction_cache: dict[tuple[str, str], list[str]] = {}
        self._c3_canonical_cache: dict[
            tuple[str, str | None, int, int],
            tuple[
                list[_CanonicalSkill],
                dict[str, _CanonicalSkill],
                dict[str, _CanonicalSkill],
                list[_CanonicalSkill],
            ],
        ] = {}
        self._cache_lock = threading.Lock()

    def clear_cache(self) -> None:
        """Clear cached free-text skill extractions and canonicalized C3 skill bundles."""
        with self._cache_lock:
            self._text_extraction_cache.clear()
            self._c3_canonical_cache.clear()

    def _get_c3_canonical_bundle(
        self, candidate: CandidateProfile
    ) -> tuple[
        list[_CanonicalSkill],
        dict[str, _CanonicalSkill],
        dict[str, _CanonicalSkill],
        list[_CanonicalSkill],
    ]:
        cache_key = (
            candidate.candidate_id,
            candidate.analysis_version,
            len(candidate.skill_details),
            len(candidate.esco_skill_ids),
        )
        with self._cache_lock:
            cached = self._c3_canonical_cache.get(cache_key)
            if cached is not None:
                return cached
        skills = self._canonicalize_c3_candidate(candidate)
        by_key = {s.canonical_key: s for s in skills}
        by_norm = {s.normalized: s for s in skills if s.normalized}
        esco_only = [s for s in skills if s.esco_skill is not None]
        bundle = (skills, by_key, by_norm, esco_only)
        with self._cache_lock:
            self._c3_canonical_cache[cache_key] = bundle
        return bundle

    def _canonicalize_c3_candidate(self, candidate: CandidateProfile) -> list[_CanonicalSkill]:
        """Build canonical candidate skills directly from authoritative C3 `skill_details`."""
        seen_keys: set[str] = set()
        ordered: list[_CanonicalSkill] = []

        for detail in candidate.skill_details:
            name = detail.name.strip()
            if not name:
                continue
            norm = normalize_skill_text(name)
            if detail.skill_id:
                key = f"esco:{detail.skill_id}"
                esco_skill = self.esco_repo.skills_by_id.get(detail.skill_id)
                if esco_skill is None:
                    esco_skill = EscoSkill(
                        skill_id=detail.skill_id,
                        preferred_label=detail.esco_label or name,
                    )
                canonical_label = detail.esco_label or esco_skill.preferred_label
                is_preferred = normalize_skill_text(name) == normalize_skill_text(canonical_label)
            else:
                if not norm:
                    continue
                key = f"norm:{norm}"
                esco_skill = None
                canonical_label = name
                is_preferred = True

            if key in seen_keys:
                continue
            seen_keys.add(key)
            ordered.append(
                _CanonicalSkill(
                    raw_label=name,
                    normalized=norm,
                    canonical_key=key,
                    canonical_label=canonical_label,
                    esco_skill=esco_skill,
                    is_preferred=is_preferred,
                )
            )

        # Include any esco_skill_ids not already covered by skill_details (defensive)
        for sid in candidate.esco_skill_ids:
            key = f"esco:{sid}"
            if key in seen_keys:
                continue
            esco_skill = self.esco_repo.skills_by_id.get(sid)
            label = esco_skill.preferred_label if esco_skill is not None else sid
            seen_keys.add(key)
            ordered.append(
                _CanonicalSkill(
                    raw_label=label,
                    normalized=normalize_skill_text(label),
                    canonical_key=key,
                    canonical_label=label,
                    esco_skill=esco_skill,
                    is_preferred=True,
                )
            )

        return ordered

    def _canonicalize_list(
        self,
        raw_skills: list[str],
        is_mandatory: bool = False,
    ) -> list[_CanonicalSkill]:
        """Normalize and deduplicate a list of skill strings by ESCO ID or normalized text."""
        seen_keys: dict[str, _CanonicalSkill] = {}
        ordered: list[_CanonicalSkill] = []

        for raw in raw_skills:
            if not raw or not str(raw).strip():
                continue
            norm = normalize_skill_text(str(raw))
            if not norm:
                continue

            esco_skill, is_preferred = self.esco_repo.resolve(str(raw))
            if esco_skill is not None:
                key = f"esco:{esco_skill.skill_id}"
                canonical_label = esco_skill.preferred_label
            else:
                key = f"norm:{norm}"
                canonical_label = str(raw).strip()

            existing = seen_keys.get(key)
            if existing is not None:
                if is_mandatory and not existing.is_mandatory:
                    upgraded = _CanonicalSkill(
                        raw_label=existing.raw_label,
                        normalized=existing.normalized,
                        canonical_key=existing.canonical_key,
                        canonical_label=existing.canonical_label,
                        esco_skill=existing.esco_skill,
                        is_preferred=existing.is_preferred or is_preferred,
                        is_mandatory=True,
                    )
                    idx = ordered.index(existing)
                    ordered[idx] = upgraded
                    seen_keys[key] = upgraded
                continue

            item = _CanonicalSkill(
                raw_label=str(raw).strip(),
                normalized=norm,
                canonical_key=key,
                canonical_label=canonical_label,
                esco_skill=esco_skill,
                is_preferred=is_preferred,
                is_mandatory=is_mandatory,
            )
            seen_keys[key] = item
            ordered.append(item)

        return ordered

    def _extract_from_text_cached(self, cache_owner_id: str, text: str) -> list[str]:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        cache_key = (cache_owner_id, digest)
        with self._cache_lock:
            cached = self._text_extraction_cache.get(cache_key)
            if cached is not None:
                return list(cached)
        extracted = self.esco_repo.extract_skills_from_text(
            text, max_skills=self.max_extracted_skills
        )
        with self._cache_lock:
            self._text_extraction_cache[cache_key] = extracted
        return list(extracted)

    def extract_candidate_skills(
        self, candidate: CandidateProfile
    ) -> tuple[list[_CanonicalSkill], str, list[str]]:
        """Return (canonical_skills, source_label, warnings) for a candidate."""
        warnings: list[str] = []

        # 1. Authoritative C3 skill_details (never re-extract from raw text).
        if candidate.skills_extraction_origin == "c3_enriched" or candidate.skill_details:
            if candidate.skill_details or candidate.esco_skill_ids:
                skills, _, _, _ = self._get_c3_canonical_bundle(candidate)
                return skills, "c3_enriched", warnings
            if candidate.skills:
                return self._canonicalize_list(candidate.skills), "c3_enriched", warnings
            warnings.append(
                "C3 enriched profile contains no extracted skills; job skills will be marked 'to_verify'."
            )
            return [], "c3_enriched", warnings

        # 2. Explicit structured skill list (e.g., synthetic profile or direct API input).
        if candidate.skills:
            origin = candidate.skills_extraction_origin or "structured"
            return self._canonicalize_list(candidate.skills), origin, warnings

        # 3. Fallback: cached ESCO free-text extraction from resume text.
        text = candidate.build_profile_text()
        if not text:
            warnings.append("Candidate has neither structured skills nor profile text.")
            return [], "none", warnings

        extracted = self._extract_from_text_cached(candidate.candidate_id, text)
        if not extracted:
            warnings.append("No ESCO skills could be extracted from candidate text.")
            return [], "text_extracted_empty", warnings
        return (
            self._canonicalize_list(extracted),
            f"esco_text_extraction:{self.esco_repo.source}",
            warnings,
        )

    def extract_job_skills(
        self, job: JobOfferProfile, mandatory_skill_labels: set[str] | None = None
    ) -> tuple[list[str], list[str], str, list[str]]:
        """Return (required_skills, optional_skills, source_label, warnings) for a job."""
        warnings: list[str] = []
        if job.required_skills or job.optional_skills:
            return (
                list(job.required_skills),
                list(job.optional_skills),
                "structured",
                warnings,
            )

        text = job.build_job_text()
        if not text:
            warnings.append("Job offer has neither structured skills nor description text.")
            return [], [], "none", warnings

        extracted = self._extract_from_text_cached(f"job:{job.job_id}", text)
        if not extracted:
            warnings.append("No ESCO skills could be extracted from job description.")
            return [], [], "text_extracted_empty", warnings

        if mandatory_skill_labels:
            req = [s for s in extracted if normalize_skill_text(s) in mandatory_skill_labels]
            opt = [s for s in extracted if normalize_skill_text(s) not in mandatory_skill_labels]
            if req:
                return req, opt, f"esco_text_extraction:{self.esco_repo.source}", warnings

        return extracted, [], f"esco_text_extraction:{self.esco_repo.source}", warnings

    def match(
        self,
        candidate: CandidateProfile,
        job: JobOfferProfile,
        mandatory_skill_labels: set[str] | None = None,
        precomputed_job_skills: tuple[list[str], list[str], str] | None = None,
    ) -> SkillsMatchResult:
        """Compute C3/ESCO-aware skill compatibility between candidate and job."""
        warnings: list[str] = []

        if self.esco_repo.source == "empty":
            warnings.append(
                "ESCO taxonomy repository is empty; falling back to normalized string matching."
            )

        if (
            (candidate.skills_extraction_origin == "c3_enriched" or candidate.skill_details)
            and (candidate.skill_details or candidate.esco_skill_ids)
        ):
            cand_skills, cand_by_key, cand_by_norm, cand_esco_skills = self._get_c3_canonical_bundle(candidate)
            cand_source = "c3_enriched"
            cand_warnings = []
        else:
            cand_skills, cand_source, cand_warnings = self.extract_candidate_skills(candidate)
            cand_by_key = {s.canonical_key: s for s in cand_skills}
            cand_by_norm = {s.normalized: s for s in cand_skills if s.normalized}
            cand_esco_skills = [s for s in cand_skills if s.esco_skill is not None]
        warnings.extend(cand_warnings)

        if precomputed_job_skills is not None:
            job_req_raw, job_opt_raw, job_source = precomputed_job_skills
        else:
            job_req_raw, job_opt_raw, job_source, job_warnings = self.extract_job_skills(
                job, mandatory_skill_labels=mandatory_skill_labels
            )
            warnings.extend(job_warnings)

        # Deduplicate job skills (required takes precedence over optional if duplicated).
        job_skills = self._canonicalize_list(job_req_raw, is_mandatory=True)
        seen_job_keys = {s.canonical_key for s in job_skills}
        for opt_skill in self._canonicalize_list(job_opt_raw, is_mandatory=False):
            if opt_skill.canonical_key not in seen_job_keys:
                job_skills.append(opt_skill)
                seen_job_keys.add(opt_skill.canonical_key)

        if not job_skills:
            warnings.append(
                "No job skills identified; skills_score is unavailable (no penalty applied)."
            )
            return SkillsMatchResult(
                score=None,
                status=ComponentStatus.UNAVAILABLE,
                matched_skills=[],
                missing_skills=[],
                to_verify_skills=[],
                job_skills_source=job_source,
                candidate_skills_source=cand_source,
                warnings=warnings,
            )

        # Automated extraction or completely empty candidate data cannot prove absence
        # of an unmatched skill -> classify as 'to_verify' ('à vérifier').
        is_extracted_source = (
            cand_source == "none"
            or cand_source == "c3_enriched"
            or cand_source.startswith("esco_text_extraction:")
            or cand_source == "text_extracted_empty"
        )

        if not cand_skills:
            unmatched_labels = [s.raw_label for s in job_skills]
            if is_extracted_source:
                reason = (
                    "candidate profile contains no skills or text"
                    if cand_source == "none"
                    else "candidate skills come from automated extraction"
                )
                warnings.append(
                    f"Unmatched skills are marked 'to_verify' ('à vérifier') because {reason}."
                )
                return SkillsMatchResult(
                    score=0.0,
                    status=ComponentStatus.AVAILABLE,
                    matched_skills=[],
                    missing_skills=[],
                    to_verify_skills=unmatched_labels,
                    job_skills_source=job_source,
                    candidate_skills_source=cand_source,
                    warnings=warnings,
                )
            return SkillsMatchResult(
                score=0.0,
                status=ComponentStatus.AVAILABLE,
                matched_skills=[],
                missing_skills=unmatched_labels,
                to_verify_skills=[],
                job_skills_source=job_source,
                candidate_skills_source=cand_source,
                warnings=warnings,
            )

        matched: list[SkillMatchDetail] = []
        missing: list[str] = []
        to_verify: list[str] = []
        total_weight = 0.0
        earned_credit = 0.0
        exact_count = 0
        alias_count = 0
        related_count = 0

        # Two-pass matching so no candidate skill is double-counted across job skills.
        consumed_cand_keys: set[str] = set()
        unmatched_job_skills: list[tuple[_CanonicalSkill, float]] = []

        # Pass 1: direct ESCO ID or normalized-name exact/alias matches (credit = 1.0)
        for jskill in job_skills:
            weight = 1.0 if jskill.is_mandatory else 0.5
            total_weight += weight

            direct = cand_by_key.get(jskill.canonical_key)
            reason = "exact_match"
            is_exact = False

            if direct is not None:
                is_exact = (
                    direct.normalized == jskill.normalized
                    or (
                        direct.esco_skill is not None
                        and jskill.esco_skill is not None
                        and direct.esco_skill.skill_id == jskill.esco_skill.skill_id
                        and direct.is_preferred
                        and jskill.is_preferred
                    )
                )
                if not is_exact:
                    reason = (
                        "c3_esco_id_match"
                        if cand_source == "c3_enriched"
                        else "esco_equivalent_alias"
                    )
            else:
                # Secondary fallback for C3 null-skill_id entries (e.g., AWS/Docker) against job labels
                name_hit = cand_by_norm.get(jskill.normalized)
                if name_hit is not None and name_hit.canonical_key not in consumed_cand_keys:
                    direct = name_hit
                    is_exact = True
                    reason = "normalized_name_match"

            if direct is not None and direct.canonical_key not in consumed_cand_keys:
                consumed_cand_keys.add(direct.canonical_key)
                match_type = MatchType.EXACT if is_exact else MatchType.ALIAS
                if match_type == MatchType.EXACT:
                    exact_count += 1
                else:
                    alias_count += 1

                earned_credit += weight * 1.0
                matched.append(
                    SkillMatchDetail(
                        job_skill=jskill.raw_label,
                        candidate_skill=direct.raw_label,
                        canonical_label=jskill.canonical_label,
                        esco_skill_id=jskill.esco_skill.skill_id if jskill.esco_skill else None,
                        match_type=match_type,
                        credit=1.0,
                        is_mandatory=jskill.is_mandatory,
                        relation_reason=reason,
                    )
                )
            else:
                unmatched_job_skills.append((jskill, weight))

        # Pass 2: related ESCO matches using only unconsumed candidate skills
        for jskill, weight in unmatched_job_skills:
            best_related: tuple[_CanonicalSkill, str] | None = None
            if jskill.esco_skill is not None and cand_esco_skills:
                for cskill in cand_esco_skills:
                    if cskill.canonical_key in consumed_cand_keys:
                        continue
                    assert cskill.esco_skill is not None
                    is_rel, rel_reason = self.esco_repo.are_related(
                        jskill.esco_skill.skill_id,
                        cskill.esco_skill.skill_id,
                    )
                    if is_rel and rel_reason is not None:
                        if best_related is None or (
                            rel_reason.startswith("shared_esco_group:")
                            and not best_related[1].startswith("shared_esco_group:")
                        ):
                            best_related = (cskill, rel_reason)
                            if rel_reason.startswith("shared_esco_group:"):
                                break

            if best_related is not None:
                cskill, rel_reason = best_related
                consumed_cand_keys.add(cskill.canonical_key)
                related_count += 1
                credit = self.related_skill_credit
                earned_credit += weight * credit
                matched.append(
                    SkillMatchDetail(
                        job_skill=jskill.raw_label,
                        candidate_skill=cskill.raw_label,
                        canonical_label=jskill.canonical_label,
                        esco_skill_id=jskill.esco_skill.skill_id if jskill.esco_skill else None,
                        match_type=MatchType.RELATED,
                        credit=credit,
                        is_mandatory=jskill.is_mandatory,
                        relation_reason=rel_reason,
                    )
                )
            elif is_extracted_source:
                to_verify.append(jskill.raw_label)
            else:
                missing.append(jskill.raw_label)

        if to_verify:
            warnings.append(
                f"{len(to_verify)} unmatched skill(s) marked 'to_verify' ('à vérifier') "
                "due to automated extraction uncertainty."
            )

        score = round(min(100.0, max(0.0, (earned_credit / total_weight) * 100.0)), 2)

        return SkillsMatchResult(
            score=score,
            status=ComponentStatus.AVAILABLE,
            matched_skills=matched,
            missing_skills=missing,
            to_verify_skills=to_verify,
            job_skills_source=job_source,
            candidate_skills_source=cand_source,
            exact_matches_count=exact_count,
            alias_matches_count=alias_count,
            related_matches_count=related_count,
            warnings=warnings,
        )
