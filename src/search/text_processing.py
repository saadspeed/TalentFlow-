"""Normalisation de texte et tokenisation adaptée aux CV techniques.

Conserve explicitement les jetons techniques sensibles à la ponctuation :
Python, SQL, C++, C#, .NET, Node.js, React, Power BI, Machine Learning,
Docker, AWS, FastAPI, PostgreSQL, etc.
"""

from __future__ import annotations

import re
import unicodedata

# Expressions multi-mots techniques reconnues pour la tokenisation et l'explication
MULTI_WORD_SKILLS: tuple[str, ...] = (
    "machine learning",
    "deep learning",
    "natural language processing",
    "computer vision",
    "power bi",
    "sql server",
    "data science",
    "data engineering",
    "data analysis",
    "big data",
    "spring boot",
    "ruby on rails",
    "asp.net",
    "rest api",
    "restful api",
    "project management",
    "human resources",
    "business intelligence",
    "ci/cd",
    "google cloud",
    "microsoft azure",
    "amazon web services",
    "scikit-learn",
    "scikit learn",
    "node.js",
    "vue.js",
    "next.js",
    "react native",
    "apache spark",
)

# Lexique de compétences techniques canoniques (affichage propre pour matched_skills)
CANONICAL_TECH_TERMS: dict[str, str] = {
    "python": "Python",
    "sql": "SQL",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "oracle": "Oracle",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "asp.net": "ASP.NET",
    "java": "Java",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "react": "React",
    "react native": "React Native",
    "angular": "Angular",
    "vue.js": "Vue.js",
    "next.js": "Next.js",
    "html": "HTML",
    "css": "CSS",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring boot": "Spring Boot",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "git": "Git",
    "linux": "Linux",
    "ci/cd": "CI/CD",
    "terraform": "Terraform",
    "jenkins": "Jenkins",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "hadoop": "Hadoop",
    "airflow": "Airflow",
    "etl": "ETL",
    "data science": "Data Science",
    "data engineering": "Data Engineering",
    "data analysis": "Data Analysis",
    "business intelligence": "Business Intelligence",
    "rest api": "REST API",
    "restful api": "REST API",
    "graphql": "GraphQL",
    "agile": "Agile",
    "scrum": "Scrum",
    "php": "PHP",
    "ruby": "Ruby",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "r": "R",
    "sap": "SAP",
    "salesforce": "Salesforce",
    "jira": "Jira",
    "selenium": "Selenium",
    "hr": "HR",
    "human resources": "Human Resources",
    "recruitment": "Recruitment",
    "accounting": "Accounting",
    "finance": "Finance",
    "audit": "Audit",
}

# Stopwords légers FR/EN uniquement pour l'explication des termes de requête
QUERY_STOPWORDS_FR_EN: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "is", "it", "of", "on", "or", "that", "the", "to", "with", "who",
        "un", "une", "des", "de", "du", "la", "le", "les", "et", "ou", "en",
        "dans", "avec", "pour", "par", "sur", "qui", "que", "est", "sont",
        "au", "aux", "ce", "cette", "ces", "je", "nous", "cherche", "recherche",
        "profil", "candidat", "maitrisant", "experience", "experienced",
        "looking", "seeking", "need", "needed",
    }
)

# Regex ordonné pour capturer d'abord les tokens techniques spéciaux
_TECH_TOKEN_RE = re.compile(
    r"""
    (?<![a-z0-9])c\+\+(?![a-z0-9])      # C++
    | (?<![a-z0-9])c\#(?![a-z0-9])      # C#
    | (?<![a-z0-9])f\#(?![a-z0-9])      # F#
    | asp\.net                          # ASP.NET
    | (?<![a-z0-9])\.net(?![a-z0-9])    # .NET
    | node\.js                          # Node.js
    | vue\.js                           # Vue.js
    | next\.js                          # Next.js
    | react\.js                         # React.js
    | angular\.js                       # Angular.js
    | scikit-learn                      # scikit-learn
    | ci/cd                             # CI/CD
    | [a-z0-9]+(?:[._-][a-z0-9]+)*      # Mots/acronymes/versions (ex: python3, sql_server)
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Alias normalisés vers une forme canonique pour améliorer le rappel lexical
_ALIASES: dict[str, str] = {
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue.js",
    "nextjs": "next.js",
    "angularjs": "angular",
    "angular.js": "angular",
    "sklearn": "scikit-learn",
    "postgres": "postgresql",
    "golang": "go",
    "ml": "machine_learning",
}


def strip_accents(text: str) -> str:
    """Supprime les diacritiques pour uniformiser FR/EN sans altérer la ponctuation."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: str) -> str:
    """Normalise légèrement un texte pour la recherche lexicale."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\xa0", " ").replace("\u200b", "")
    cleaned = strip_accents(cleaned).lower()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_category_value(category: str | None) -> str | None:
    """Normalise un libellé de catégorie au format `UPPER_SNAKE_CASE`."""
    if not category:
        return None
    s = strip_accents(str(category)).strip().upper()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^A-Z0-9_]", "", s)
    return s or None


def tokenize_cv(text: str, *, include_phrases: bool = True, drop_query_stopwords: bool = False) -> list[str]:
    """Tokenise un texte de CV ou une requête en préservant les compétences techniques.

    Args:
        text: Texte brut (CV ou requête).
        include_phrases: Ajoute des jetons composés (`power_bi`, `machine_learning`, ...)
            afin d'améliorer la précision BM25 sur les expressions techniques.
        drop_query_stopwords: Supprime les mots outils FR/EN (utile pour les explications).

    Returns:
        Liste ordonnée de tokens normalisés.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = _TECH_TOKEN_RE.findall(normalized)
    result: list[str] = []
    for tok in tokens:
        if tok != ".net":
            tok = tok.strip("._-")
        if not tok:
            continue
        tok = _ALIASES.get(tok, tok)
        if drop_query_stopwords and tok in QUERY_STOPWORDS_FR_EN:
            continue
        result.append(tok)

    if include_phrases:
        for phrase in MULTI_WORD_SKILLS:
            if phrase in normalized:
                phrase_tok = phrase.replace(" ", "_").replace("-", "_")
                result.append(phrase_tok)

    return result


def extract_known_skills(text: str) -> list[str]:
    """Identifie les compétences techniques connues présentes dans un texte.

    Utilisé uniquement pour enrichir l'affichage (`matched_skills`) et les
    explications vérifiables — ne remplace pas l'extraction structurée ESCO du module 3.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    found: list[str] = []
    seen_canonical: set[str] = set()

    # Vérification des expressions multi-mots d'abord
    for phrase in MULTI_WORD_SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            canonical = CANONICAL_TECH_TERMS.get(phrase)
            if canonical and canonical not in seen_canonical:
                seen_canonical.add(canonical)
                found.append(canonical)

    # Vérification des jetons individuels
    for tok in _TECH_TOKEN_RE.findall(normalized):
        raw_lower = tok.lower()
        tok_clean = raw_lower if raw_lower == ".net" else raw_lower.strip("._-")
        canonical = CANONICAL_TECH_TERMS.get(tok_clean)
        if canonical and canonical not in seen_canonical:
            # Éviter les faux positifs pour "r" seul sauf si clairement entouré
            if tok_clean == "r" and len(tok_clean) == 1:
                continue
            seen_canonical.add(canonical)
            found.append(canonical)

    return found


# Motifs de négation ou de simple souhait/formation future (FR & EN)
_NEGATION_OR_PLANNED_RE = re.compile(
    r"""
    \b(?:
        no\s+experience\s+(?:in|with|of)
        | without\s+(?:any\s+)?(?:experience\s+(?:in|with)\s+)?
        | not\s+(?:familiar|experienced|proficient)\s+with
        | lack(?:s|ing)?\s+(?:experience\s+(?:in|with)\s+)?
        | never\s+used
        | planning\s+to\s+learn
        | plan\s+to\s+learn
        | want(?:s)?\s+to\s+learn
        | willing\s+to\s+learn
        | interested\s+in\s+learning
        | eager\s+to\s+learn
        | hoping\s+to\s+learn
        | will\s+learn
        | currently\s+learning
        | learning\s+basics\s+of
        | sans\s+(?:experience\s+(?:en|avec)\s+)?
        | pas\s+d['’]?\s*experience\s+(?:en|avec|de)
        | pas\s+de\s+(?:maitrise|connaissance)\s+(?:de|en|du)
        | aucune\s+(?:experience|connaissance|maitrise)\s+(?:en|avec|de|du)
        | ne\s+maitrise\s+pas
        | souhaite\s+apprendre
        | envisage\s+d['’]?\s*apprendre
        | prevoi[ts]\s+d['’]?\s*apprendre
        | en\s+cours\s+d['’]?\s*apprentissage\s+(?:de|du)
        | compte\s+apprendre
    )\b
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _skill_boundary_pattern(skill: str) -> re.Pattern[str]:
    """Construit une regex avec frontières strictes pour une compétence technique.

    Garantit notamment :
    - `Java` ne correspond pas à `JavaScript`
    - `C` ne correspond pas à `Accounting`, `C++` ni `C#`
    - `C++`, `C#`, `.NET`, `Node.js` sont préservés exactement.
    """
    norm = normalize_text(skill)
    if not norm:
        return re.compile(r"(?!x)x")
    escaped = re.escape(norm)
    # Frontière gauche et droite qui interdit les caractères alphanumériques et +/#/. collés
    left = r"(?<![a-z0-9_+#])" if not norm.startswith(".") else r"(?<![a-z0-9_+#])"
    right = r"(?![a-z0-9_+#])"
    # Cas particulier : `.net` ne doit pas matcher `something.network`
    if norm == ".net":
        return re.compile(r"(?<![a-z0-9_])\.net(?![a-z0-9_])")
    # Cas particulier : `c` ne doit pas matcher `c++` ou `c#`
    if norm == "c":
        return re.compile(r"(?<![a-z0-9_])c(?![a-z0-9_+#])")
    return re.compile(f"{left}{escaped}{right}")


def _is_occurrence_negated_or_planned(norm_text: str, start: int, end: int) -> bool:
    """Indique si une occurrence de compétence est niée ou prévue en formation future."""
    # Inspecte uniquement la clause locale précédant la compétence (jusqu'à la ponctuation)
    lookback = norm_text[max(0, start - 70) : start]
    # Coupe au dernier séparateur de proposition forte
    clause = re.split(r"[.;\n!?()]", lookback)[-1]
    return bool(_NEGATION_OR_PLANNED_RE.search(clause))


def text_contains_skill(text: str, skill: str, *, require_attested: bool = True) -> bool:
    """Vérifie avec frontières strictes si `skill` apparaît de façon attestée dans `text`."""
    norm_text = normalize_text(text)
    if not norm_text:
        return False
    pattern = _skill_boundary_pattern(skill)
    for match in pattern.finditer(norm_text):
        if not require_attested:
            return True
        if not _is_occurrence_negated_or_planned(norm_text, match.start(), match.end()):
            return True
    return False


def skills_match_exact(required_skill: str, candidate_skill: str) -> bool:
    """Compare deux libellés de compétences de façon exacte (avec résolution d'alias)."""
    r_norm = normalize_text(required_skill)
    c_norm = normalize_text(candidate_skill)
    if not r_norm or not c_norm:
        return False
    r_canon = CANONICAL_TECH_TERMS.get(r_norm, _ALIASES.get(r_norm, r_norm)).lower()
    c_canon = CANONICAL_TECH_TERMS.get(c_norm, _ALIASES.get(c_norm, c_norm)).lower()
    if r_canon == c_canon:
        return True
    # Tolère une correspondance exacte sur frontière (ex: "Python (computer programming)" ESCO)
    # mais interdit "Java" <-> "JavaScript" ou "C" <-> "Accounting" / "C++".
    return bool(_skill_boundary_pattern(r_norm).search(c_norm))


def extract_attested_skills(text: str) -> list[str]:
    """Extrait les compétences techniques connues effectivement attestées (non niées/prévues)."""
    found: list[str] = []
    for skill in extract_known_skills(text):
        if text_contains_skill(text, skill, require_attested=True):
            found.append(skill)
    return found
