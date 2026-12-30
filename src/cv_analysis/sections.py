"""Repérage des rubriques d'un CV : expérience, formation, compétences, autre.

Les CV du corpus arrivent sous deux formes : des lignes séparées, ou un texte
aplati sur une seule ligne. On accepte donc un titre seul en fin de ligne, et un
titre avec majuscule au milieu du texte s'il introduit clairement un contenu.
"""

from __future__ import annotations

import re
from bisect import bisect_right

EXPERIENCE, INTERNSHIP, EDUCATION, SKILLS, OTHER = "experience", "internship", "education", "skills", "other"

_TITLES = {
    EXPERIENCE: r"(?:professional|work|relevant|employment|career)\s+(?:experience|history|background)|experience|experiences"
    r"|employment|company\s+details|expériences?(?:\s+professionnelles?)?|parcours\s+professionnel|missions?",
    INTERNSHIP: r"internships?(?:\s+experience)?|stages?(?:\s+(?:et\s+alternance|professionnels?))?|alternances?",
    EDUCATION: r"education(?:\s+(?:and|&)\s+training|\s+details|al\s+background)?|academic\s+(?:background|qualifications?)|qualifications?"
    r"|formations?(?:\s+académiques?)?|études|diplômes?|parcours\s+académique|cursus",
    SKILLS: r"(?:technical\s+|key\s+|core\s+)?skills?(?:\s+details?)?|skill\s+highlights|highlights|core\s+qualifications|competenc(?:ies|es)"
    r"|compétences?(?:\s+techniques?)?|technologies|outils",
    OTHER: r"summary|professional\s+summary|profile|profil|objective|objectif|accomplishments|certifications?|languages?|langues?"
    r"|interests?|hobbies|loisirs|centres?\s+d['’]intérêts?|projects?|projets?|references?|affiliations?|publications?|volunteer(?:ing)?|bénévolat"
    r"|additional\s+information|personal\s+information",
}
_ANY = "|".join(f"(?P<{kind}>{pattern})" for kind, pattern in _TITLES.items())
_LINE_TITLE = re.compile(rf"(?:^|(?<=[.;] ))[ \t]*(?:[•*#-]+[ \t]*)?(?:{_ANY})[ \t]*(?:[:：]|$)", re.IGNORECASE | re.MULTILINE)

# Titre au milieu d'un texte aplati : majuscule obligatoire, puis une majuscule, un chiffre ou une puce.
_INLINE = {
    EXPERIENCE: r"(?:Professional |Work |Relevant )?Experience|Work History|Employment History|Company Details"
    r"|(?:PROFESSIONAL |WORK )?EXPERIENCE|WORK HISTORY|Expériences? [Pp]rofessionnelles?",
    # « Formation Docker prévue » n'est pas un titre : un diplôme ou une date doit suivre.
    EDUCATION: r"Education(?: and Training| Details)?|EDUCATION(?: AND TRAINING)?"
    r"|Formations?(?=\s*:|\s+(?:Master|Licence|Bac|BTS|DUT|Dipl|Doctorat|Cycle|Ing[ée]nieur|\d))",
    SKILLS: r"(?:Technical |Key |Core )?Skills(?: Details)?|Skill Details|SKILLS|Highlights|Core Qualifications|Compétences(?: [Tt]echniques)?",
    OTHER: r"(?:Professional )?Summary|Accomplishments|Certifications|Interests|Additional Information|Affiliations|Langues|Loisirs",
}
_INLINE_TITLE = re.compile(
    r"(?<![\w-])(?:" + "|".join(f"(?P<{k}>{p})" for k, p in _INLINE.items()) + r")(?=\s*:|\s+(?:[A-ZÀ-Ý0-9•*(]))"
)


# « Experience » et « Education » servent aussi à nommer des métiers.
_QUALIFIES = re.compile(
    r"\b(?:customer|user|guest|client|patient|digital|special|higher|physical|health|adult|continuing|childhood|secondary"
    r"|elementary|board\s+of|department\s+of|ministry\s+of|years?['’]?(?:\s+of)?|ans\s+d['’]?|soft|communication|computer|language)\s*$",
    re.IGNORECASE,
)
_JOB_WORD = re.compile(
    r"\s*(?:manager|designer|specialist|lead|officer|analyst|director|coordinator|teacher|consultant|engineer|assistant|program|department)\b",
    re.IGNORECASE,
)


class Sections:
    """Rubrique en vigueur à chaque position du texte."""

    def __init__(self, text: str):
        found = {m.start(): m.lastgroup for m in _INLINE_TITLE.finditer(text) if self._introduces(text, m)}
        found.update({m.start(): m.lastgroup for m in _LINE_TITLE.finditer(text)})
        self._starts = sorted(found)
        self._kinds = [found[start] for start in self._starts]

    @staticmethod
    def _introduces(text: str, match: re.Match[str]) -> bool:
        """« Customer Experience Manager » et « Special Education Teacher » n'ouvrent pas de rubrique."""
        before, after = text[max(0, match.start() - 30) : match.start()], text[match.end() : match.end() + 30]
        if _QUALIFIES.search(before):
            return False
        # « Education Coordinator » est un métier, « Experience Engineer 2018 » un titre suivi d'un poste.
        return match.lastgroup != EDUCATION or not _JOB_WORD.match(after)

    def at(self, position: int) -> str | None:
        index = bisect_right(self._starts, position) - 1
        return self._kinds[index] if index >= 0 else None
