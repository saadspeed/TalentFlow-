"""Point d'entrée du module : un texte de CV entre, un profil vérifiable sort.

    profile = analyze_cv(resume_text)   # un texte seul ; ESCO est lu dans data/processed/
    profile = analyze_candidate(row, lexicon, today=date.today())   # une ligne de ``candidates``
    public_analysis(profile)   # la réponse de l'API, décrite dans docs/cv_analysis/CONTRAT_JSON.md

Ni base, ni réseau. Avec un lexique et une date fournis, le résultat ne dépend que des
entrées. C2 peut traiter tout le corpus avec un seul lexique ; C4 lit ``CvProfile``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any

from src.cv_analysis import experience
from src.cv_analysis.domain import CvProfile, Period, PeriodKind, PositionFact, Span, Status
from src.cv_analysis.education import display_label, extract_education
from src.cv_analysis.lexicon import Lexicon, load_lexicons
from src.cv_analysis.sections import EDUCATION, Sections
from src.cv_analysis.skills import extract_skills

ANALYSIS_VERSION = "c3-rules-5"
"""À incrémenter dès qu'une règle change un résultat : C2 et C5 s'en servent pour savoir quoi recalculer."""

ARCHIVES = frozenset({"Resume.csv", "UpdatedResumeDataSet.txt"})
ARCHIVE_DATE = date(2015, 7, 1)
"""Date donnée à « présent » dans les deux jeux de CV importés, écrits entre 2011 et 2021 environ.

Choisie sur des CV qui déclarent eux-mêmes leur expérience, et vérifiée sur une autre moitié :
l'écart médian tombe à 0, contre +11 ans en lisant « présent » à la date de 2026.
"""

_POSITION_WINDOW = 80
_SENTENCE_END = re.compile(r"\n|(?<!\bInc)(?<!\bLtd)(?<!\bCo)(?<!\bCorp)(?<!\bSr)(?<!\bJr)[.;](?=\s)")
_FIELD_GAP = 60


def analyze_candidate(
    row: Mapping[str, Any], lexicon: Lexicon, today: date, occupations: Lexicon | None = None
) -> CvProfile:
    """Analyse une ligne de la table ``candidates`` ou de ``resumes_clean.csv``.

    L'API et l'export passent tous deux par ici : un candidat a la même durée partout.
    """
    reference = ARCHIVE_DATE if row.get("source_dataset") in ARCHIVES else today
    return analyze_cv(row["resume_text"], row["candidate_id"], lexicon, reference, occupations, latest=today)


def analyze_cv(
    resume_text: str,
    candidate_id: str | None = None,
    lexicon: Lexicon | None = None,
    reference: date | None = None,
    occupations: Lexicon | None = None,
    latest: date | None = None,
) -> CvProfile:
    """Analyse un CV. Le texte suffit : sans lexique, ceux de ``data/processed/`` sont chargés une fois.

    ``reference`` est la date à laquelle « présent » est interprété, aujourd'hui par défaut. Une date
    passée est une supposition : la durée qui en dépend est signalée comme estimée.
    Si une période du CV cite une date plus récente, elle la remplace, sans dépasser ``latest``.
    Une année isolée ne compte pas : ce peut être l'échéance d'un certificat.
    """
    if lexicon is None:
        lexicon, default_occupations = load_lexicons()
        occupations = default_occupations if occupations is None else occupations
    now = latest or date.today()
    reference = reference or now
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
        reference_month=_month(month),
        reference_is_estimate=(reference.year, reference.month) < (now.year, now.month),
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
    tout le CV inventerait des postes. La date sert de confirmation, dans la même
    phrase : « Worked with the CEO. May 2012 - Current Accountant » n'est pas un CEO.
    """
    facts = []
    for period in periods:
        if period.kind not in (PeriodKind.WORK, PeriodKind.INTERNSHIP):
            continue
        first, last = period.span
        begin = max(0, first - _POSITION_WINDOW)
        begin = max((m.end() for m in _SENTENCE_END.finditer(text, begin, first)), default=begin)
        stop = _SENTENCE_END.search(text, last, last + _POSITION_WINDOW)
        window = text[begin : stop.start() if stop else last + _POSITION_WINDOW]
        nearby = [
            (max(first - (begin + end), begin + start - last), (begin + start, begin + end), entry)
            for (start, end), entry in occupations.find(window)
            # Un mot coupé par la fenêtre ferait d'« engineering » un « engineer ».
            if not (text[max(0, begin + start - 1) : begin + start].isalnum() or text[begin + end : begin + end + 1].isalnum())
        ]
        if nearby:
            _, span, entry = min(nearby, key=lambda item: item[0])
            concept = entry.ids[0] if len(entry.ids) == 1 else None
            facts.append(PositionFact(text[slice(*span)], concept, span, period.span))
    return tuple(facts)


def public_analysis(profile: CvProfile) -> dict[str, Any]:
    """Les cinq champs du contrat React, puis l'estimation et les stages. Aucune phrase du CV."""
    accepted = profile.skills_with(Status.ACCEPTED)
    return {
        "candidate_id": profile.candidate_id,
        "skills": _unique(fact.name for fact in accepted),
        "esco_normalized_skills": _unique(fact.esco_label for fact in accepted if fact.esco_label),
        "experience_years": profile.experience_years,
        "education": _unique(display_label(fact) for fact in profile.education),
        "experience_is_estimated": profile.experience_is_estimated,
        "experience_reference_date": profile.reference_month if profile.experience_is_estimated else None,
        "internships": [_internship(p) for p in profile.periods if p.kind is PeriodKind.INTERNSHIP and p.is_consistent],
    }


def _month(index: int, year_only: bool = False) -> str:
    return f"{index // 12:04d}" if year_only else f"{index // 12:04d}-{index % 12 + 1:02d}"


def _internship(period: Period) -> dict[str, Any]:
    """Dates telles qu'écrites. Un stage « en cours » n'a ni fin ni durée : rien n'est supposé."""
    return {
        "start": _month(period.start, period.year_only),
        "end": None if period.ongoing else _month(period.end, period.year_only),
        "months": None if period.ongoing else (period.end - period.start) or None,
    }


def _unique(labels) -> list[str]:
    """Sans doublon, casse ignorée, ordre d'apparition conservé."""
    seen: dict[str, str] = {}
    for label in labels:
        seen.setdefault(label.casefold(), label)
    return list(seen.values())
