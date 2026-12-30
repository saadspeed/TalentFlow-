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
