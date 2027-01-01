"""FastAPI router for Module 6: LLM-backed Interview Generation."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from psycopg import Error as PsycopgError

from backend.database import get_connection
from backend.schemas.interviews import (
    InterviewGenerateRequest,
    InterviewListResponse,
    InterviewResponse,
    LLMHealthResponse,
)
from backend.services.interview_llm import (
    InterviewLLMService,
    LLMGenerationError,
    LLMTimeoutError,
    LLMUnavailableError,
)

router = APIRouter(prefix="/api/interviews", tags=["Interviews IA"])


def get_db():
    """Provide a PostgreSQL connection per request."""
    with get_connection() as conn:
        yield conn


def get_llm_service() -> InterviewLLMService:
    """Provide the configured LLM interview generation service."""
    return InterviewLLMService()


_SELECT_JOINED = """
    SELECT gi.interview_id, gi.job_id, gi.candidate_id,
           gi.interview_type, gi.language, gi.question_count,
           gi.questions_json, gi.model_name, gi.created_at,
           j.job_title, j.company_name, c.category
    FROM generated_interviews gi
    JOIN job_offers j ON j.job_id = gi.job_id
    JOIN candidates c ON c.candidate_id = gi.candidate_id
"""


def _row_to_response(row: dict) -> dict:
    questions_payload = row.get("questions_json") or {}
    if isinstance(questions_payload, str):
        questions_payload = json.loads(questions_payload)
    return {
        "interview_id": row["interview_id"],
        "job_id": row["job_id"],
        "candidate_id": row["candidate_id"],
        "interview_type": row["interview_type"],
        "language": row["language"],
        "question_count": row["question_count"],
        "model_name": row["model_name"],
        "categories": questions_payload.get("categories", []),
        "created_at": row["created_at"],
        "job_title": row.get("job_title"),
        "company_name": row.get("company_name"),
        "category": row.get("category"),
    }


@router.get("/health", response_model=LLMHealthResponse)
def interviews_llm_health(llm: InterviewLLMService = Depends(get_llm_service)):
    """Check LLM provider availability without exposing secrets."""
    return llm.check_health()


@router.get("", response_model=InterviewListResponse)
def list_interviews(
    job_id: Optional[str] = Query(default=None, max_length=100),
    candidate_id: Optional[str] = Query(default=None, max_length=100),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    conn=Depends(get_db),
):
    """List saved generated interviews with optional job_id and candidate_id filters."""
    conditions: list[str] = []
    params: list[object] = []

    if job_id and job_id.strip():
        conditions.append("gi.job_id = %s")
        params.append(job_id.strip())

    if candidate_id and candidate_id.strip():
        conditions.append("gi.candidate_id = %s")
        params.append(candidate_id.strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) AS total FROM generated_interviews gi {where_clause}",
                params,
            )
            total = cur.fetchone()["total"]

            cur.execute(
                f"""
                {_SELECT_JOINED}
                {where_clause}
                ORDER BY gi.created_at DESC, gi.interview_id DESC
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset],
            )
            rows = cur.fetchall()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture de l'historique des entretiens.",
        )

    return {
        "total": total,
        "interviews": [_row_to_response(r) for r in rows],
    }


@router.post("/generate", response_model=InterviewResponse, status_code=status.HTTP_201_CREATED)
def generate_interview(
    payload: InterviewGenerateRequest,
    conn=Depends(get_db),
    llm: InterviewLLMService = Depends(get_llm_service),
):
    """Generate a personalized interview guide using the configured LLM and save it."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, job_title, job_description, company_name FROM job_offers WHERE job_id = %s",
                (payload.job_id,),
            )
            job = cur.fetchone()
            if not job:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Offre '{payload.job_id}' introuvable.",
                )

            cur.execute(
                "SELECT candidate_id, resume_text, category FROM candidates WHERE candidate_id = %s",
                (payload.candidate_id,),
            )
            candidate = cur.fetchone()
            if not candidate:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Candidat '{payload.candidate_id}' introuvable.",
                )
    except HTTPException:
        raise
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la récupération du contexte offre/candidat.",
        )

    context = {
        "job_id": job["job_id"],
        "job_title": job["job_title"],
        "job_description": job["job_description"],
        "company_name": job["company_name"],
        "candidate_id": candidate["candidate_id"],
        "resume_text": candidate["resume_text"],
        "category": candidate["category"],
    }

    try:
        generated = llm.generate_interview(
            context=context,
            interview_type=payload.interview_type,
            language=payload.language,
            question_count=payload.question_count,
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))
    except LLMGenerationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))

    questions_json = json.dumps({"categories": generated["categories"]}, ensure_ascii=False)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO generated_interviews (
                    interview_id, job_id, candidate_id,
                    interview_type, language, question_count,
                    questions_json, model_name
                )
                VALUES (
                    'int_' || LPAD(nextval('generated_interviews_id_seq')::text, 5, '0'),
                    %s, %s, %s, %s, %s, %s::jsonb, %s
                )
                RETURNING interview_id
                """,
                (
                    payload.job_id,
                    payload.candidate_id,
                    payload.interview_type,
                    payload.language,
                    payload.question_count,
                    questions_json,
                    generated["model_name"],
                ),
            )
            int_id = cur.fetchone()["interview_id"]
            cur.execute(f"{_SELECT_JOINED} WHERE gi.interview_id = %s", (int_id,))
            saved = cur.fetchone()
        conn.commit()
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de l'enregistrement de l'entretien généré.",
        )

    return _row_to_response(saved)


@router.get("/{interview_id}", response_model=InterviewResponse)
def get_interview(interview_id: str, conn=Depends(get_db)):
    """Retrieve a saved interview guide by ID."""
    try:
        with conn.cursor() as cur:
            cur.execute(f"{_SELECT_JOINED} WHERE gi.interview_id = %s", (interview_id,))
            row = cur.fetchone()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture de l'entretien.",
        )

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entretien '{interview_id}' introuvable.",
        )
    return _row_to_response(row)
