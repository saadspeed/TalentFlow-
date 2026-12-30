"""FastAPI router for Module 8: Recruitment Tracking Pipeline."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from psycopg import Error as PsycopgError
from psycopg.errors import UniqueViolation

from backend.database import get_connection
from backend.schemas.tracking import (
    ApplicationCreate,
    ApplicationHistoryResponse,
    ApplicationItem,
    ApplicationListResponse,
    ApplicationStage,
    ApplicationStageUpdate,
)

router = APIRouter(prefix="/api/tracking", tags=["Recruitment Tracking"])


def get_db():
    """Provide a PostgreSQL connection per request."""
    with get_connection() as conn:
        yield conn


_SELECT_JOINED = """
    SELECT a.application_id, a.candidate_id, a.job_id, a.stage,
           j.job_title, j.company_name, c.category,
           a.created_at, a.updated_at
    FROM applications a
    JOIN candidates c ON c.candidate_id = a.candidate_id
    JOIN job_offers j ON j.job_id = a.job_id
"""


@router.get("", response_model=ApplicationListResponse)
def list_applications(
    job_id: Optional[str] = Query(default=None, max_length=100),
    stage: Optional[ApplicationStage] = Query(default=None),
    search: Optional[str] = Query(default=None, max_length=150),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    conn=Depends(get_db),
):
    """List applications with optional job, stage, and candidate search filters."""
    conditions: list[str] = []
    params: list[object] = []

    if job_id and job_id.strip():
        conditions.append("a.job_id = %s")
        params.append(job_id.strip())

    if stage:
        conditions.append("a.stage = %s")
        params.append(stage)

    if search and search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(a.candidate_id ILIKE %s OR a.application_id ILIKE %s)")
        params.extend([like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) AS total FROM applications a {where_clause}",
                params,
            )
            total = cur.fetchone()["total"]

            cur.execute(
                f"""
                {_SELECT_JOINED}
                {where_clause}
                ORDER BY a.updated_at DESC, a.application_id ASC
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset],
            )
            rows = cur.fetchall()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture du suivi de recrutement.",
        )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "applications": rows,
    }


@router.post("", response_model=ApplicationItem, status_code=status.HTTP_201_CREATED)
def create_application(payload: ApplicationCreate, conn=Depends(get_db)):
    """Add an existing candidate to an existing job offer at stage 'received'."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT candidate_id FROM candidates WHERE candidate_id = %s",
                (payload.candidate_id,),
            )
            if not cur.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Candidat '{payload.candidate_id}' introuvable.",
                )

            cur.execute(
                "SELECT job_id FROM job_offers WHERE job_id = %s",
                (payload.job_id,),
            )
            if not cur.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Offre '{payload.job_id}' introuvable.",
                )

            cur.execute(
                """
                INSERT INTO applications (application_id, candidate_id, job_id, stage)
                VALUES (
                    'app_' || LPAD(nextval('applications_id_seq')::text, 5, '0'),
                    %s, %s, 'received'
                )
                RETURNING application_id
                """,
                (payload.candidate_id, payload.job_id),
            )
            app_id = cur.fetchone()["application_id"]

            cur.execute(
                """
                INSERT INTO application_stage_history (application_id, previous_stage, new_stage)
                VALUES (%s, NULL, 'received')
                """,
                (app_id,),
            )

            cur.execute(f"{_SELECT_JOINED} WHERE a.application_id = %s", (app_id,))
            created = cur.fetchone()
        conn.commit()
    except HTTPException:
        conn.rollback()
        raise
    except UniqueViolation:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Le candidat '{payload.candidate_id}' est déjà rattaché à l'offre '{payload.job_id}'."
            ),
        )
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la création de la candidature.",
        )

    return created


@router.get("/{application_id}", response_model=ApplicationItem)
def get_application(application_id: str, conn=Depends(get_db)):
    """Retrieve a single application by ID."""
    try:
        with conn.cursor() as cur:
            cur.execute(f"{_SELECT_JOINED} WHERE a.application_id = %s", (application_id,))
            row = cur.fetchone()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture de la candidature.",
        )

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidature '{application_id}' introuvable.",
        )
    return row


@router.patch("/{application_id}", response_model=ApplicationItem)
def update_application_stage(
    application_id: str,
    payload: ApplicationStageUpdate,
    conn=Depends(get_db),
):
    """Update an application's stage and record the change in history atomically."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT stage FROM applications WHERE application_id = %s FOR UPDATE",
                (application_id,),
            )
            current = cur.fetchone()
            if not current:
                conn.rollback()
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Candidature '{application_id}' introuvable.",
                )

            previous_stage = current["stage"]
            if previous_stage != payload.stage:
                cur.execute(
                    """
                    UPDATE applications
                    SET stage = %s,
                        updated_at = NOW()
                    WHERE application_id = %s
                    """,
                    (payload.stage, application_id),
                )
                cur.execute(
                    """
                    INSERT INTO application_stage_history (application_id, previous_stage, new_stage)
                    VALUES (%s, %s, %s)
                    """,
                    (application_id, previous_stage, payload.stage),
                )

            cur.execute(f"{_SELECT_JOINED} WHERE a.application_id = %s", (application_id,))
            updated = cur.fetchone()
        conn.commit()
    except HTTPException:
        raise
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la mise à jour de l'étape.",
        )

    return updated


@router.get("/{application_id}/history", response_model=ApplicationHistoryResponse)
def get_application_history(application_id: str, conn=Depends(get_db)):
    """Return chronological stage transitions for a given application."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT application_id FROM applications WHERE application_id = %s",
                (application_id,),
            )
            if not cur.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Candidature '{application_id}' introuvable.",
                )

            cur.execute(
                """
                SELECT history_id, application_id, previous_stage, new_stage, changed_at
                FROM application_stage_history
                WHERE application_id = %s
                ORDER BY changed_at ASC, history_id ASC
                """,
                (application_id,),
            )
            history = cur.fetchall()
    except HTTPException:
        raise
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture de l'historique.",
        )

    return {"application_id": application_id, "history": history}
