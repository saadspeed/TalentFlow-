"""Point d'entrée du module : un texte de CV entre, un profil vérifiable sort.

    profile = analyze_candidate(row, lexicon, today=date.today())   # une ligne de ``candidates``
    public_analysis(profile)   # les cinq champs de frontend/API_CONTRACTS.md

Fonctions pures : ni base, ni réseau, ni horloge. C2 peut traiter tout le
corpus en boucle avec un seul lexique ; C4 lit ``CvProfile`` directement.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from src.cv_analysis import experience
from src.cv_analysis.domain import CvProfile, Period, PeriodKind, PositionFact, Span, Status
from src.cv_analysis.education import display_label, extract_education
from src.cv_analysis.lexicon import Lexicon
from src.cv_analysis.sections import EDUCATION, Sections
from src.cv_analysis.skills import extract_skills

ANALYSIS_VERSION = "c3-rules-2"
"""À incrémenter dès qu'une règle change un résultat : C2 et C5 s'en servent pour savoir quoi recalculer."""

ARCHIVES = frozenset({"Resume.csv", "UpdatedResumeDataSet.txt"})
ARCHIVE_DATE = date(2015, 7, 1)
"""Date donnée à « présent » dans les deux jeux de CV importés, écrits entre 2011 et 2021 environ.

Choisie sur des CV qui déclarent eux-mêmes leur expérience, et vérifiée sur une autre moitié :
l'écart médian tombe à 0, contre +11 ans en lisant « présent » à la date de 2026.
"""

_POSITION_WINDOW = 80
_FIELD_GAP = 60


def analyze_candidate(
    row: Mapping[str, Any], lexicon: Lexicon, today: date, occupations: Lexicon | None = None
) -> CvProfile:
    """Analyse une ligne de la table ``candidates`` ou de ``resumes_clean.csv``.

    L'API et l'export passent tous deux par ici : un candidat a la même durée partout.
    """
    reference = ARCHIVE_DATE if row.get("source_dataset") in ARCHIVES else today
    return analyze_cv(row["candidate_id"], row["resume_text"], lexicon, reference, occupations, latest=today)


def analyze_cv(
    candidate_id: str,
    resume_text: str,
    lexicon: Lexicon,
    reference: date,
    occupations: Lexicon | None = None,
    latest: date | None = None,
) -> CvProfile:
    """Analyse un CV. ``reference`` est la date à laquelle « présent » est interprété.

    Si une période du CV cite une date plus récente, elle la remplace, sans dépasser ``latest``.
    Une année isolée ne compte pas : ce peut être l'échéance d'un certificat.
    """
    layout = Sections(resume_text)
    month = experience.month_index(reference.year, reference.month)
    if latest:
        written = experience.last_written_month(resume_text, experience.month_index(latest.year, latest.month))
        month = max(month, written or month)
    periods = experience.extract_periods(resume_text, month, layout)
    months, status = experience.total_experience(periods, month)
    education = extract_education(resume_text, layout)
    # Le domaine d'un diplôme (« Bachelor : Computer Science ») relève de la formation.
    facts = tuple(
        fact
        for fact in extract_skills(resume_text, lexicon, layout)
        if not any(_is_field_of_study(resume_text, layout, degree.span, fact.span[0]) for degree in education)
    )
    return CvProfile(
        candidate_id=candidate_id,
        version=ANALYSIS_VERSION,
        lexicon_version=lexicon.version,
        reference_month=f"{month // 12:04d}-{month % 12 + 1:02d}",
        facts=facts,
        periods=periods,
        experience_months=months,
        experience_status=status,
        education=education,
        positions=_positions(resume_text, occupations, periods) if occupations else (),
    )


def _is_field_of_study(text: str, layout: Sections, degree: Span, start: int) -> bool:
    """Vrai dans le libellé du diplôme, ou juste après : « Bachelor of Arts , Psychology 2010 »."""
    if degree[0] <= start < degree[1]:
        return True
    gap = text[degree[1] : start]
    return 0 <= start - degree[1] <= _FIELD_GAP and layout.at(start) == EDUCATION and "\n" not in gap and ". " not in gap


def _positions(text: str, occupations: Lexicon, periods: tuple[Period, ...]) -> tuple[PositionFact, ...]:
    """Le métier ESCO le plus proche de chaque période de travail.

    ESCO contient des mots isolés (« general », « host ») : les chercher dans
    tout le CV inventerait des postes. La date sert de confirmation.
    """
    facts = []
    for period in periods:
        if period.kind not in (PeriodKind.WORK, PeriodKind.INTERNSHIP):
            continue
        first, last = period.span
        begin = max(0, first - _POSITION_WINDOW, text.rfind("\n", 0, first) + 1)
        line_end = text.find("\n", last)
        window = text[begin : min(last + _POSITION_WINDOW, line_end if line_end >= 0 else len(text))]
        nearby = [
            (max(first - (begin + end), begin + start - last), (begin + start, begin + end), entry)
            for (start, end), entry in occupations.find(window)
        ]
        if nearby:
            _, span, entry = min(nearby, key=lambda item: item[0])
            concept = entry.ids[0] if len(entry.ids) == 1 else None
            facts.append(PositionFact(text[slice(*span)], concept, span, period.span))
    return tuple(facts)


def public_analysis(profile: CvProfile) -> dict[str, Any]:
    """Les cinq champs du contrat React. Aucune preuve, position ou phrase du CV."""
    accepted = profile.skills_with(Status.ACCEPTED)
    return {
        "candidate_id": profile.candidate_id,
        "skills": _unique(fact.name for fact in accepted),
        "esco_normalized_skills": _unique(fact.esco_label for fact in accepted if fact.esco_label),
        "experience_years": profile.experience_years,
        "education": _unique(display_label(fact) for fact in profile.education),
    }


def _unique(labels) -> list[str]:
    """Sans doublon, casse ignorée, ordre d'apparition conservé."""
    seen: dict[str, str] = {}
    for label in labels:
        seen.setdefault(label.casefold(), label)
    return list(seen.values())
