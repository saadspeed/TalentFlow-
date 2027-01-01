"""Read-only ESCO skills taxonomy index backed by PostgreSQL (with CSV fallback).

Never modifies, truncates, drops, or deletes any database table.
"""

from __future__ import annotations

import csv
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ESCO_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "skills"

# Single-word ultra-short tokens that cause false positives when extracted from prose.
_NOISY_SHORT_ALIASES = frozenset(
    {
        "a", "an", "as", "at", "be", "by", "do", "go", "hi", "id", "in", "is", "it",
        "no", "of", "on", "or", "so", "to", "up", "us", "we", "ma", "ba", "bs", "ms",
        "hr", "pr", "qa", "pm", "bi", "ui", "ux", "pc", "os", "ip", "tv", "ad", "ai",
        "ml", "dl", "db", "ci", "cd", "js", "ts", "py", "cs", "vb", "r", "c",
    }
)

# Preserve technical symbols inside tokens (e.g., C++, C#, .NET, Node.js, CI/CD)
_TOKEN_CLEAN_RE = re.compile(r"[^\w+#./\- ]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")


def normalize_skill_text(text: str) -> str:
    """Normalize a skill label while preserving technical tokens like C++, C#, .NET."""
    if not text:
        return ""
    cleaned = text.strip().casefold()
    cleaned = cleaned.replace("\xa0", " ").replace("_", " ")
    # Remove parenthetical disambiguator like "Python (computer programming)" only
    # when checking lookup aliases — handled separately in index construction.
    cleaned = _TOKEN_CLEAN_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" .-/")
    return cleaned


def _split_pipe_values(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in str(raw).split("|") if part and part.strip()]


@dataclass(frozen=True)
class EscoSkill:
    """Canonical ESCO skill concept."""

    skill_id: str
    preferred_label: str
    alternative_labels: tuple[str, ...] = ()
    skill_type: str | None = None
    reuse_level: str | None = None
    skill_groups: tuple[str, ...] = ()
    occupation_ids: frozenset[str] = field(default_factory=frozenset)


class EscoRepository:
    """In-memory indexed ESCO taxonomy supporting exact, alias, and related matching."""

    def __init__(self, skills: list[EscoSkill] | None = None, source: str = "empty") -> None:
        self.source = source
        self.skills_by_id: dict[str, EscoSkill] = {}
        # normalized label -> (skill_id, is_preferred_exact)
        self._label_index: dict[str, tuple[str, bool]] = {}
        # token length -> set of normalized phrases for fast text extraction
        self._phrase_index_by_len: dict[int, set[str]] = {}
        self.max_phrase_tokens: int = 0
        # skill_group -> set of skill_ids
        self._group_to_skills: dict[str, set[str]] = {}
        # occupation_id -> set of skill_ids (essential + optional)
        self._occupation_to_skills: dict[str, set[str]] = {}
        # Precomputed normalized skill group sets for fast O(1) are_related() checks
        self._norm_groups_by_id: dict[str, frozenset[str]] = {}

        if skills:
            for skill in skills:
                self._index_skill(skill)

    def _register_label(self, raw_label: str, skill_id: str, is_preferred: bool) -> None:
        norm = normalize_skill_text(raw_label)
        if not norm:
            return
        existing = self._label_index.get(norm)
        # Prefer exact preferred_label over alternative_label when colliding.
        if existing is None or (is_preferred and not existing[1]):
            self._label_index[norm] = (skill_id, is_preferred)

        token_count = len(norm.split())
        if 1 <= token_count <= 6:
            # Skip noisy ultra-short terms from *text* extraction index (still valid for explicit skill lists!)
            if token_count == 1 and (len(norm) <= 2 or norm in _NOISY_SHORT_ALIASES):
                return
            self._phrase_index_by_len.setdefault(token_count, set()).add(norm)
            if token_count > self.max_phrase_tokens:
                self.max_phrase_tokens = token_count

    def _index_skill(self, skill: EscoSkill) -> None:
        self.skills_by_id[skill.skill_id] = skill
        self._register_label(skill.preferred_label, skill.skill_id, is_preferred=True)

        # Also register base label without ESCO parenthetical qualifier, e.g.
        # "Python (computer programming)" -> "python"
        if "(" in skill.preferred_label:
            base_label = re.sub(r"\s*\([^)]*\)\s*", " ", skill.preferred_label).strip()
            if base_label:
                self._register_label(base_label, skill.skill_id, is_preferred=False)

        for alt in skill.alternative_labels:
            self._register_label(alt, skill.skill_id, is_preferred=False)

        norm_groups: set[str] = set()
        for group in skill.skill_groups:
            norm_group = normalize_skill_text(group)
            if norm_group:
                norm_groups.add(norm_group)
                self._group_to_skills.setdefault(norm_group, set()).add(skill.skill_id)
        if norm_groups:
            self._norm_groups_by_id[skill.skill_id] = frozenset(norm_groups)

        for occ_id in skill.occupation_ids:
            self._occupation_to_skills.setdefault(occ_id, set()).add(skill.skill_id)

    def __len__(self) -> int:
        return len(self.skills_by_id)

    def resolve(self, raw_skill: str) -> tuple[EscoSkill | None, bool]:
        """Resolve a raw skill name to (EscoSkill, is_preferred_label)."""
        norm = normalize_skill_text(raw_skill)
        if not norm:
            return None, False
        entry = self._label_index.get(norm)
        if entry is None:
            return None, False
        skill_id, is_preferred = entry
        return self.skills_by_id.get(skill_id), is_preferred

    def are_related(
        self,
        skill_id_a: str,
        skill_id_b: str,
        min_shared_occupations: int = 3,
    ) -> tuple[bool, str | None]:
        """Check whether two distinct ESCO skills are related via taxonomy group or occupation.

        Requires either a shared ESCO `skill_group` or at least `min_shared_occupations`
        shared essential occupations to avoid weak co-occurrence false positives.
        """
        if skill_id_a == skill_id_b:
            return False, None
        groups_a = self._norm_groups_by_id.get(skill_id_a)
        groups_b = self._norm_groups_by_id.get(skill_id_b)
        if groups_a and groups_b:
            shared_groups = groups_a & groups_b
            if shared_groups:
                return True, f"shared_esco_group:{min(shared_groups)}"

        if min_shared_occupations > 0:
            skill_a = self.skills_by_id.get(skill_id_a)
            skill_b = self.skills_by_id.get(skill_id_b)
            if skill_a is not None and skill_b is not None:
                shared_occs = skill_a.occupation_ids & skill_b.occupation_ids
                if len(shared_occs) >= min_shared_occupations:
                    return True, f"shared_esco_occupations:{len(shared_occs)}"

        return False, None

    def extract_skills_from_text(self, text: str, max_skills: int = 60) -> list[str]:
        """Extract ESCO skill labels from free text using longest-match n-gram lookup."""
        if not text or self.max_phrase_tokens == 0:
            return []

        norm_text = normalize_skill_text(text)
        tokens = _WORD_TOKEN_RE.findall(norm_text)
        if not tokens:
            return []

        found_ids: set[str] = set()
        extracted_labels: list[str] = []
        n = len(tokens)
        i = 0
        max_len = min(self.max_phrase_tokens, 6)

        while i < n and len(extracted_labels) < max_skills:
            matched_len = 0
            matched_skill_id: str | None = None
            for length in range(min(max_len, n - i), 0, -1):
                phrases = self._phrase_index_by_len.get(length)
                if not phrases:
                    continue
                candidate_phrase = " ".join(tokens[i : i + length])
                if candidate_phrase in phrases:
                    entry = self._label_index.get(candidate_phrase)
                    if entry is not None:
                        matched_len = length
                        matched_skill_id = entry[0]
                        break
            if matched_skill_id is not None:
                if matched_skill_id not in found_ids:
                    found_ids.add(matched_skill_id)
                    extracted_labels.append(self.skills_by_id[matched_skill_id].preferred_label)
                i += matched_len
            else:
                i += 1

        return extracted_labels

    @classmethod
    def from_postgres(cls, load_occupation_links: bool = True) -> EscoRepository:
        """Load ESCO skills, taxonomy groups, and optional occupation links from PostgreSQL."""
        from backend.database import get_connection

        skill_groups_map: dict[str, tuple[str, ...]] = {}
        occ_map: dict[str, set[str]] = {}
        skills: list[EscoSkill] = []

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT skill_id, skill_group FROM skill_taxonomy")
                for row in cur.fetchall():
                    groups = tuple(_split_pipe_values(row.get("skill_group")))
                    if groups:
                        skill_groups_map[row["skill_id"]] = groups

                if load_occupation_links:
                    cur.execute(
                        """
                        SELECT skill_id, occupation_id
                        FROM occupation_skills
                        WHERE relation_type = 'essential'
                        """
                    )
                    for row in cur.fetchall():
                        occ_map.setdefault(row["skill_id"], set()).add(row["occupation_id"])

                cur.execute(
                    """
                    SELECT skill_id, preferred_label, alternative_labels, skill_type, reuse_level
                    FROM skills
                    """
                )
                for row in cur.fetchall():
                    sid = row["skill_id"]
                    alts = tuple(_split_pipe_values(row.get("alternative_labels")))
                    skills.append(
                        EscoSkill(
                            skill_id=sid,
                            preferred_label=row["preferred_label"],
                            alternative_labels=alts,
                            skill_type=row.get("skill_type"),
                            reuse_level=row.get("reuse_level"),
                            skill_groups=skill_groups_map.get(sid, ()),
                            occupation_ids=frozenset(occ_map.get(sid, ())),
                        )
                    )

        return cls(skills=skills, source="postgresql")

    @classmethod
    def from_csv(
        cls,
        esco_dir: str | Path | None = None,
        load_occupation_links: bool = True,
    ) -> EscoRepository:
        """Load ESCO taxonomy from processed CSV files (offline fallback)."""
        base = Path(esco_dir) if esco_dir is not None else DEFAULT_ESCO_DIR
        skills_csv = base / "esco_skills_clean.csv"
        taxonomy_csv = base / "skills_taxonomy.csv"
        relations_csv = base / "esco_relations_clean.csv"

        if not skills_csv.exists():
            raise FileNotFoundError(f"ESCO skills CSV not found: {skills_csv}")

        groups_map: dict[str, tuple[str, ...]] = {}
        if taxonomy_csv.exists():
            with open(taxonomy_csv, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    groups = tuple(_split_pipe_values(row.get("skill_group")))
                    if groups:
                        groups_map[row["skill_id"]] = groups

        occ_map: dict[str, set[str]] = {}
        if load_occupation_links and relations_csv.exists():
            with open(relations_csv, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("relationType", row.get("relation_type")) == "essential":
                        occ_map.setdefault(row["skill_id"], set()).add(row["occupation_id"])

        skills: list[EscoSkill] = []
        with open(skills_csv, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sid = row["skill_id"]
                skills.append(
                    EscoSkill(
                        skill_id=sid,
                        preferred_label=row["preferred_label"],
                        alternative_labels=tuple(_split_pipe_values(row.get("alternative_labels"))),
                        skill_type=row.get("skillType", row.get("skill_type")) or None,
                        reuse_level=row.get("reuseLevel", row.get("reuse_level")) or None,
                        skill_groups=groups_map.get(sid, ()),
                        occupation_ids=frozenset(occ_map.get(sid, ())),
                    )
                )

        return cls(skills=skills, source="csv")

    @classmethod
    def from_skill_dicts(cls, items: list[dict[str, Any]]) -> EscoRepository:
        """Build a lightweight in-memory repository (useful for unit tests)."""
        skills = [
            EscoSkill(
                skill_id=str(item["skill_id"]),
                preferred_label=str(item["preferred_label"]),
                alternative_labels=tuple(item.get("alternative_labels", ())),
                skill_type=item.get("skill_type"),
                reuse_level=item.get("reuse_level"),
                skill_groups=tuple(item.get("skill_groups", ())),
                occupation_ids=frozenset(item.get("occupation_ids", ())),
            )
            for item in items
        ]
        return cls(skills=skills, source="memory")


_DEFAULT_REPO_LOCK = threading.Lock()
_DEFAULT_REPO: EscoRepository | None = None


def get_default_esco_repository() -> EscoRepository:
    """Return a lazily cached ESCO repository (PostgreSQL first, CSV fallback)."""
    global _DEFAULT_REPO
    if _DEFAULT_REPO is not None:
        return _DEFAULT_REPO

    with _DEFAULT_REPO_LOCK:
        if _DEFAULT_REPO is not None:
            return _DEFAULT_REPO
        try:
            _DEFAULT_REPO = EscoRepository.from_postgres(load_occupation_links=True)
        except Exception:
            try:
                _DEFAULT_REPO = EscoRepository.from_csv(load_occupation_links=True)
            except Exception:
                _DEFAULT_REPO = EscoRepository(skills=[], source="empty")
        return _DEFAULT_REPO


def set_default_esco_repository(repo: EscoRepository | None) -> None:
    """Override or reset the cached default ESCO repository (mainly for testing)."""
    global _DEFAULT_REPO
    with _DEFAULT_REPO_LOCK:
        _DEFAULT_REPO = repo
