"""GET /api/candidates/{candidate_id}/analysis — module 3, analyse des CV.

Lecture seule. À enregistrer une seule fois dans backend/main.py :

    from backend.routers.cv_analysis import router as cv_analysis_router
    app.include_router(cv_analysis_router)
"""

import logging
from datetime import date
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from psycopg import Error as DatabaseError

from backend.database import get_connection
from backend.schemas.cv_analysis import CandidateAnalysis
from src.cv_analysis.lexicon import Lexicon, load_extra_terms
from src.cv_analysis.service import analyze_candidate, public_analysis

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Analyse CV"])

CandidateId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]

_lexicon: Lexicon | None = None
_lexicon_lock = Lock()


def _unavailable(reason: str) -> HTTPException:
    logger.warning("Analyse CV indisponible : %s", reason)
    return HTTPException(status_code=503, detail="CV analysis unavailable")


def get_lexicon() -> Lexicon:
    """Lexique ESCO, construit au premier appel puis gardé en mémoire.

    Redémarrer l'API après un nouvel import ESCO. Un échec n'est pas mémorisé.
    """
    global _lexicon
    if _lexicon is None:
        with _lexicon_lock:
            if _lexicon is None:
                try:
                    with get_connection() as conn, conn.cursor() as cur:
                        cur.execute("SELECT skill_id, preferred_label, alternative_labels FROM skills")
                        rows = cur.fetchall()
                except DatabaseError as error:
                    raise _unavailable(type(error).__name__) from None
                if not rows:
                    raise _unavailable("table skills vide")
                _lexicon = Lexicon.from_rows(rows, load_extra_terms())
    return _lexicon


def get_candidate(candidate_id: CandidateId) -> dict:
    """Le CV et sa provenance. La connexion est rendue avant le calcul NLP."""
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT candidate_id, source_dataset, resume_text FROM candidates WHERE candidate_id = %s", (candidate_id,)
            )
            row = cur.fetchone()
    except DatabaseError as error:
        raise _unavailable(type(error).__name__) from None
    if row is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return row


@router.get("/api/candidates/{candidate_id}/analysis", response_model=CandidateAnalysis)
def get_candidate_analysis(candidate: Annotated[dict, Depends(get_candidate)]):
    # Appelé ici et non en dépendance : un identifiant invalide ou inconnu ne doit pas charger ESCO.
    return public_analysis(analyze_candidate(candidate, get_lexicon(), date.today()))
