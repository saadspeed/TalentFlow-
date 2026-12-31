"""Objets métier de l'analyse de CV.

Aucune dépendance externe : C2, C4 et C5 peuvent importer ce fichier seul.
Ces objets sont internes. Ils contiennent des extraits du CV et ne doivent
jamais être renvoyés tels quels par l'API (voir ``service.public_analysis``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

Span = tuple[int, int]
"""Positions dans ``resume_text``, en caractères Python : début inclus, fin exclue."""


class Status(str, Enum):
    """Ce que le CV dit réellement d'une compétence mentionnée."""

    ACCEPTED = "accepted"  # attestée
    NEGATED = "negated"  # niée : « Aucune expérience Docker »
    PLANNED = "planned"  # souhaitée ou en cours d'acquisition : « Formation Docker prévue »
    UNCERTAIN = "uncertain"  # mot courant possible : « I go to meetings »


class DegreeStatus(str, Enum):
    STATED = "stated"  # mentionné sans indication contraire
    IN_PROGRESS = "in_progress"


class PeriodKind(str, Enum):
    WORK = "work"
    INTERNSHIP = "internship"
    EDUCATION = "education"
    UNKNOWN = "unknown"


class ExperienceStatus(str, Enum):
    COMPUTED = "computed"
    UNCERTAIN = "uncertain"  # dates contradictoires ou trop imprécises
    UNKNOWN = "unknown"  # aucune période professionnelle datée


@dataclass(frozen=True)
class SkillFact:
    label: str  # texte exact du CV : resume_text[span[0]:span[1]]
    skill_id: str | None  # identifiant ESCO, None si absent d'ESCO ou ambigu
    span: Span
    method: str  # exact | alias | term | context
    status: Status
    name: str  # graphie de référence, « Python » pour « PYTHON »
    esco_label: str | None = None
    candidates: tuple[str, ...] = ()  # concepts possibles quand l'alias est ambigu


@dataclass(frozen=True)
class Period:
    """Intervalle de mois. Un mois vaut ``année * 12 + (mois - 1)``, fin exclue."""

    start: int
    end: int
    span: Span
    kind: PeriodKind
    year_only: bool = False
    ongoing: bool = False

    @property
    def is_consistent(self) -> bool:
        return self.start <= self.end


@dataclass(frozen=True)
class EducationFact:
    label: str
    span: Span
    status: DegreeStatus


@dataclass(frozen=True)
class PositionFact:
    """Poste occupé, retenu seulement s'il jouxte une période de travail datée."""

    label: str
    occupation_id: str | None
    span: Span
    period: Span  # position de la période associée


@dataclass(frozen=True)
class CvProfile:
    """Analyse complète et traçable d'un CV. Vue interne pour C2, C4 et C5."""

    candidate_id: str | None  # None si l'appelant n'a donné que le texte
    version: str
    lexicon_version: str
    reference_month: str  # « 2026-12 », sert à interpréter « présent »
    reference_is_estimate: bool = False  # date historique supposée, et non la date du jour
    facts: tuple[SkillFact, ...] = ()
    periods: tuple[Period, ...] = ()
    experience_months: int | None = None
    experience_status: ExperienceStatus = ExperienceStatus.UNKNOWN
    education: tuple[EducationFact, ...] = ()
    positions: tuple[PositionFact, ...] = ()

    @property
    def experience_years(self) -> float | None:
        """Années avec une décimale. None signifie inconnu, jamais zéro."""
        if self.experience_months is None:
            return None
        return round(self.experience_months / 12, 1)

    @property
    def experience_is_estimated(self) -> bool:
        """Vrai si le total compte un emploi « en cours » dont la fin a été supposée."""
        ongoing = any(p.ongoing and p.kind is PeriodKind.WORK for p in self.periods)
        return self.reference_is_estimate and ongoing and self.experience_months is not None

    def skills_with(self, status: Status) -> tuple[SkillFact, ...]:
        """Une seule mention par compétence, dans l'ordre d'apparition.

        Regroupement par nom et non par concept ESCO : ESCO range « Bash » et
        « PowerShell » sous « computer programming », la RH veut voir les deux.
        """
        unique: dict[str, SkillFact] = {}
        for fact in self.facts:
            if fact.status is status:
                unique.setdefault(fact.name.casefold(), fact)
        return tuple(unique.values())
