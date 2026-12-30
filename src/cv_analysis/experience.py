"""Durée d'expérience : lire les périodes, écarter les études, fusionner les chevauchements.

Convention : une période va du mois de début inclus au mois de fin exclu.
« janvier 2021 à janvier 2023 » vaut 24 mois. Une année seule vaut janvier :
« 2019 - 2021 » vaut 24 mois, la moyenne exacte de tous les cas possibles.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from src.cv_analysis import sections
from src.cv_analysis.domain import ExperienceStatus, Period, PeriodKind

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            "january jan janvier janv", "february feb février févr fév fevrier fevr", "march mar mars",
            "april apr avril avr", "may mai", "june jun juin", "july jul juillet juil", "august aug août aout",
            "september sept sep septembre", "october oct octobre", "november nov novembre",
            "december dec décembre déc decembre",
        ),
        start=1,
    )
    for name in names.split()
}  # fmt: skip
_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_YEAR = r"(?:19[5-9]\d|20\d\d)"
_NOW = (
    r"present|current(?:ly)?|now|today|till\s+date|to\s+date|ongoing|présent|actuel(?:lement)?|aujourd['’]hui"
    r"|ce\s+jour|maintenant|en\s+cours"
)


def _date(tag: str) -> str:
    return (
        rf"(?:(?P<name{tag}>{_NAMES})\.?,?\s*(?P<y1{tag}>{_YEAR})"
        rf"|(?P<y2{tag}>{_YEAR})[-/](?P<m2{tag}>0[1-9]|1[0-2])(?!\d)"
        rf"|(?:(?P<d3{tag}>\d{{1,2}})[/.])?(?P<m3{tag}>0?[1-9]|1[0-2]|[12]\d|3[01])[-/.](?P<y3{tag}>{_YEAR})"
        rf"|(?P<y4{tag}>{_YEAR}))(?!\d)"
    )


_RANGE = re.compile(
    rf"(?<![\d/.-]){_date('a')}\s*(?:[-–—－]+|\bto\b|\buntil\b|\btill\b|\bthrough\b|\bà\b|\bau\b|\ba\b|\bjusqu['’](?:à|en|au))\s*"
    rf"(?:{_date('b')}|(?P<now>(?:{_NOW})\b))",
    re.IGNORECASE,
)
_SINCE = re.compile(rf"\b(?:since|depuis)\s+(?:le\s+)?{_date('a')}", re.IGNORECASE)

_WORK_CUE = re.compile(
    r"\b(?:missions?|postes?|worked|working|employed|employment|company|client|consultant|freelance|cdi|cdd"
    r"|travaillé|emploi|salarié|entreprise|société)\b",
    re.IGNORECASE,
)
_STUDY_CUE = re.compile(
    r"\b(?:universit\w*|school|college|école|lycée|degree|bachelor\w*|master\w*|licence|diplom\w*|diplôme\w*|baccalauréat|bac"
    r"|b\.?tech|b\.?sc|m\.?sc|phd|doctorat|formation|études|student|étudiante?|certification\w*|gpa)\b",
    re.IGNORECASE,
)
# « stage » est aussi un mot anglais (« stage costumes », « sound stage ») : il faut un début de phrase ou un mot français devant.
_INTERNSHIP_CUE = re.compile(
    r"\b(?:intern|internship|stagiaire|alternance|alternante?|apprentice\w*|apprentissage)\b"
    r"|(?:(?:^|[\n.;:,(–-])\s*|\b(?:en|un|mon|de|du|le|ce|mes|des|ces|les)\s+)stages?\b"
    r"(?!\s+(?:hands?|managers?|management|crew|directors?|technicians?|lighting|costumes?|actors?)\b)",
    re.IGNORECASE,
)
_LINE_BREAK = re.compile(r"\n|[.;](?=\s)")


def month_index(year: int, month: int) -> int:
    return year * 12 + month - 1


def _read(match: re.Match[str], tag: str) -> tuple[int, bool] | None:
    """Mois lu, et ``True`` si seule l'année est fiable."""
    if match[f"name{tag}"]:
        return month_index(int(match[f"y1{tag}"]), _MONTHS[match[f"name{tag}"].lower()]), False
    if match[f"y2{tag}"]:
        return month_index(int(match[f"y2{tag}"]), int(match[f"m2{tag}"])), False
    if match[f"y3{tag}"]:
        year, second = int(match[f"y3{tag}"]), int(match[f"m3{tag}"])
        first = int(match[f"d3{tag}"]) if match[f"d3{tag}"] else None
        if first is None:
            return (month_index(year, second), False) if second <= 12 else None
        if first > 12 >= second:  # 15/01/2019
            return month_index(year, second), False
        if second > 12 >= first >= 1:  # 01/15/2019
            return month_index(year, first), False
        return month_index(year, 1), True  # 03/04/2019 : jour et mois indiscernables
    return month_index(int(match[f"y4{tag}"]), 1), True


def _whole_words(text: str, end: int) -> int:
    """Recule jusqu'à une fin de mot : coupé, « internal » se lirait « intern »."""
    while 0 < end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        end -= 1
    return end


def _kind(text: str, span: tuple[int, int], layout: sections.Sections) -> PeriodKind:
    section = layout.at(span[0])
    if section == sections.EDUCATION:
        return PeriodKind.EDUCATION
    if section == sections.INTERNSHIP:
        return PeriodKind.INTERNSHIP
    begin = max((m.end() for m in _LINE_BREAK.finditer(text, max(0, span[0] - 150), span[0])), default=max(0, span[0] - 150))
    stop = _LINE_BREAK.search(text, span[1], span[1] + 100)
    context = text[begin : stop.start() if stop else _whole_words(text, span[1] + 100)]
    if section == sections.EXPERIENCE or _WORK_CUE.search(context):
        return PeriodKind.INTERNSHIP if _INTERNSHIP_CUE.search(context) else PeriodKind.WORK
    if _STUDY_CUE.search(context):
        return PeriodKind.EDUCATION
    return PeriodKind.INTERNSHIP if _INTERNSHIP_CUE.search(context) else PeriodKind.UNKNOWN


def extract_periods(text: str, reference: int, layout: sections.Sections) -> tuple[Period, ...]:
    """Toutes les périodes datées, avec leur nature et leur position."""
    periods = []
    ranges = list(_RANGE.finditer(text))
    covered = [m.span() for m in ranges]
    since = [m for m in _SINCE.finditer(text) if not any(a < m.end() and m.start() < b for a, b in covered)]
    for match in sorted([*ranges, *since], key=lambda m: m.start()):
        start = _read(match, "a")
        ongoing = match.re is _SINCE or bool(match["now"])
        end = (reference, False) if ongoing else _read(match, "b")
        if start is None or end is None:
            continue
        periods.append(
            Period(
                start=start[0],
                end=end[0],
                span=match.span(),
                kind=_kind(text, match.span(), layout),
                year_only=start[1] or end[1],
                ongoing=ongoing,
            )
        )
    return tuple(periods)


def last_written_month(text: str, limit: int) -> int | None:
    """Date la plus récente citée dans une période, sans dépasser ``limit`` : le CV n'est pas plus ancien."""
    dates = [_read(m, "a") for m in _RANGE.finditer(text)] + [_read(m, "b") for m in _RANGE.finditer(text) if not m["now"]]
    dates += [_read(m, "a") for m in _SINCE.finditer(text)]
    return max((date[0] for date in dates if date and date[0] <= limit), default=None)


def merged_months(periods: Iterable[Period]) -> int:
    """Nombre de mois distincts : deux missions simultanées ne comptent qu'une fois."""
    total, reached = 0, None
    for period in sorted(periods, key=lambda p: p.start):
        begin = period.start if reached is None else max(period.start, reached)
        if period.end > begin:
            total += period.end - begin
            reached = period.end
    return total


def total_experience(periods: Iterable[Period], reference: int) -> tuple[int | None, ExperienceStatus]:
    """Total professionnel, ou None si le texte ne permet pas de l'établir.

    Les stages sont exclus : ils sont listés à part (règle validée par C1 le 30/12/2026).
    """
    work = [p for p in periods if p.kind is PeriodKind.WORK]
    if not work:
        return None, ExperienceStatus.UNKNOWN
    if any(not p.is_consistent or p.end > reference for p in work):
        return None, ExperienceStatus.UNCERTAIN
    total = merged_months(work)
    if total == 0:
        return None, ExperienceStatus.UNCERTAIN  # « 2019 - 2019 », ou emploi en cours commencé à la date du CV
    return total, ExperienceStatus.COMPUTED
