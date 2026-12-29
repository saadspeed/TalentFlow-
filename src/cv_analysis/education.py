"""Diplômes et formations explicitement mentionnés."""

from __future__ import annotations

import re

from src.cv_analysis import sections
from src.cv_analysis.domain import DegreeStatus, EducationFact

# Formes reconnues partout dans le CV.
_DEGREE = re.compile(
    r"(?<![\w.])(?:"
    r"(?i:ph\.?\s?d\.?|doctorate|doctorat|doctor\s+of\s+\w+)"
    r"|(?i:master(?:['’]?s)?\s+(?:degree|of\s+(?:science|arts|business|engineering|technology|commerce|education|computer|social|public|fine|laws?)))"
    r"|Master['’]?s?\s+(?:in|en|[1-2]\b|[Ii]nformatique|[Rr]echerche|[Pp]rofessionnel)|Mastère|M[12]\s+(?=[A-ZÀ-Ý])|MBA|M\.B\.A\.?"
    r"|(?i:bachelor(?:['’]?s)?(?:\s+(?:degree|of\s+\w+|in|en))|licence\s+(?:professionnelle|pro|fondamentale|appliquée|en|d['’e])|licence\s+informatique)"
    r"|(?i:diplôme\s+(?:d['’]\s?\w+|de\s+\w+|universitaire)|cycle\s+(?:d['’])?ingénieur|ingénieur\s+d['’]état)"
    r"|(?i:associate(?:['’]?s)?\s+(?:degree|of\s+(?:arts|science|applied)|in\s+applied)|high\s+school\s+diploma|baccalauréat|bac\s?\+\s?\d)"
    r"|BTS|DUT|DEUG|DEUST|GED"
    r"|[BM]\.?\s?Tech\b\.?|[BM]\.\s?S\.?c?\.?(?!\w)|[BM]Sc\b|[BM]\.\s?[AE]\.?(?!\w)|[BM]\.?\s?Com\b\.?|[BM]CA\b"
    r"|(?:BS|BA|MS|MA|BE|ME)\s+in\s+(?=[A-Z])"
    r")"
)
# Formes trop ambiguës hors de la rubrique formation : « MS Office », « Scrum Master ».
_SHORT_DEGREE = re.compile(r"(?<![\w.])(?:Master|Licence|Bachelor|Bac|Diploma|BS|BA|MS|MA|BE)\b(?!['’])")
_SOFTWARE = re.compile(r"\s+(?:office|word|excel|access|outlook|power\s?point|project|visio|sql|windows|dos|publisher|exchange|teams)\b", re.IGNORECASE)
_NOT_A_DEGREE = re.compile(r"(?:scrum|web|head|grand|quarter|toast|driver['’]?s?|driving|software)\s*$", re.IGNORECASE)

_STOP = re.compile(
    r"\n|[.;|•*](?=\s|$)|,\s|\s[-–—－]\s|\s(?:at|from|obtained|obtenue?|graduated|required|with)\s|\s(?:à|au)\s+l?['’]?"
    r"|\s\(?(?:19|20)\d\d|\s(?:Company|City|University|College|Institute|School|Université|École|Faculté|EMSI|ENSA)\b"
    r"|\s(?:January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
_IN_PROGRESS = re.compile(
    r"\b(?:en\s+cours|in\s+progress|ongoing|pursuing|expected|anticipated|currently\s+(?:enrolled|studying)|actuellement\s+en|présent|present|current)\b",
    re.IGNORECASE,
)
_REQUIREMENT = re.compile(r"\b(?:required|preferred|or\s+equivalent|requise?|exigée?|souhaitée?|minimum)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"\n|[.;](?=\s+[A-ZÀ-Ý]|\s*$)")
_MAX_LABEL = 90
_WINDOW = 300


def extract_education(text: str, layout: sections.Sections) -> tuple[EducationFact, ...]:
    matches = {m.start(): m for m in _DEGREE.finditer(text)}
    covered = [m.span() for m in matches.values()]
    for match in _SHORT_DEGREE.finditer(text):
        # « Diploma » dans « High School Diploma » n'est pas un second diplôme ; « MS Office » n'est pas un master.
        inside = any(start <= match.start() < end for start, end in covered)
        if not inside and not _SOFTWARE.match(text, match.end()) and layout.at(match.start()) == sections.EDUCATION:
            matches[match.start()] = match

    facts: list[EducationFact] = []
    ordered = [matches[start] for start in sorted(matches)]
    for index, match in enumerate(ordered):
        if facts and match.start() < facts[-1].span[1]:
            continue  # déjà compris dans le diplôme précédent
        if _NOT_A_DEGREE.search(text[max(0, match.start() - 15) : match.start()]):
            continue
        following = ordered[index + 1].start() if index + 1 < len(ordered) else len(text)
        limit = min(following, match.end() + _MAX_LABEL)
        stop = _STOP.search(text, match.end(), limit)
        end = stop.start() if stop else limit
        if not stop and limit < following and limit < len(text):
            end = max(match.end(), text.rfind(" ", match.end(), limit))
        label = text[match.start() : end].rstrip(" ,:;-–(")
        end = match.start() + len(label)

        earliest = max(0, match.start() - _WINDOW)
        begin = max((m.end() for m in _SENTENCE.finditer(text, earliest, match.start())), default=earliest)
        latest = min(following, end + _WINDOW)
        closing = _SENTENCE.search(text, end, latest)
        clause = text[begin : closing.start() if closing else latest]
        if _REQUIREMENT.search(clause):
            continue
        status = DegreeStatus.IN_PROGRESS if _IN_PROGRESS.search(clause) else DegreeStatus.STATED
        facts.append(EducationFact(label=label, span=(match.start(), end), status=status))
    return tuple(facts)


def display_label(fact: EducationFact) -> str:
    """Libellé public : « en cours » reste visible même s'il était loin du diplôme."""
    label = re.sub(r"\s+([:,])", r"\1", " ".join(fact.label.split()))
    if fact.status is DegreeStatus.IN_PROGRESS and not _IN_PROGRESS.search(label):
        return f"{label} (en cours)"
    return label
