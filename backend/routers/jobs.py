"""FastAPI router for Module 1: Job Offers CRUD."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from psycopg import Error as PsycopgError

from backend.database import get_connection
from backend.schemas.jobs import (
    JobCreate,
    JobDetail,
    JobListResponse,
    JobStatus,
    JobStatusUpdate,
    JobUpdate,
)

router = APIRouter(prefix="/api/jobs", tags=["Job Offers"])


def get_db():
    """Provide a PostgreSQL connection per request."""
    with get_connection() as conn:
        yield conn


@router.get("", response_model=JobListResponse)
def list_jobs(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: Optional[JobStatus] = Query(default=None, alias="status"),
    search: Optional[str] = Query(default=None, max_length=200),
    conn=Depends(get_db),
):
    """List job offers from PostgreSQL with optional status and search filters."""
    conditions: list[str] = []
    params: list[object] = []

    if status_filter:
        conditions.append("status = %s")
        params.append(status_filter)

    if search and search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(job_title ILIKE %s OR company_name ILIKE %s OR job_id ILIKE %s)")
        params.extend([like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS total FROM job_offers {where_clause}", params)
            total = cur.fetchone()["total"]

            cur.execute(
                f"""
                SELECT job_id, job_title, company_name, location, contract_type,
                       status, description_length, created_at, updated_at
                FROM job_offers
                {where_clause}
                ORDER BY created_at DESC, job_id ASC
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset],
            )
            jobs = cur.fetchall()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture des offres d'emploi.",
        )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": jobs,
    }


@router.get("/{job_id}", response_model=JobDetail)
def get_job(job_id: str, conn=Depends(get_db)):
    """Retrieve a single job offer with full description."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, job_title, job_description, company_name,
                       location, contract_type, status, description_length,
                       created_at, updated_at
                FROM job_offers
                WHERE job_id = %s
                """,
                (job_id,),
            )
            job = cur.fetchone()
    except PsycopgError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture de l'offre d'emploi.",
        )

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Offre '{job_id}' introuvable.",
        )
    return job


@router.post("", response_model=JobDetail, status_code=status.HTTP_201_CREATED)
def create_job(payload: JobCreate, conn=Depends(get_db)):
    """Create a new job offer with concurrency-safe job_id generation."""
    desc_len = len(payload.job_description)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO job_offers (
                    job_id, job_title, job_description, company_name,
                    description_length, location, contract_type, status
                )
                VALUES (
                    'job_' || LPAD(nextval('job_offers_id_seq')::text, 5, '0'),
                    %s, %s, %s, %s, %s, %s, 'published'
                )
                RETURNING job_id, job_title, job_description, company_name,
                          location, contract_type, status, description_length,
                          created_at, updated_at
                """,
                (
                    payload.job_title,
                    payload.job_description,
                    payload.company_name,
                    desc_len,
                    payload.location,
                    payload.contract_type,
                ),
            )
            created = cur.fetchone()
        conn.commit()
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la création de l'offre d'emploi.",
        )
    return created


@router.put("/{job_id}", response_model=JobDetail)
def update_job(job_id: str, payload: JobUpdate, conn=Depends(get_db)):
    """Update an existing job offer."""
    desc_len = len(payload.job_description)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE job_offers
                SET job_title = %s,
                    company_name = %s,
                    job_description = %s,
                    description_length = %s,
                    location = %s,
                    contract_type = %s,
                    status = COALESCE(%s, status),
                    updated_at = NOW()
                WHERE job_id = %s
                RETURNING job_id, job_title, job_description, company_name,
                          location, contract_type, status, description_length,
                          created_at, updated_at
                """,
                (
                    payload.job_title,
                    payload.company_name,
                    payload.job_description,
                    desc_len,
                    payload.location,
                    payload.contract_type,
                    payload.status,
                    job_id,
                ),
            )
            updated = cur.fetchone()
        if not updated:
            conn.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Offre '{job_id}' introuvable.",
            )
        conn.commit()
    except HTTPException:
        raise
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la mise à jour de l'offre d'emploi.",
        )
    return updated


@router.patch("/{job_id}/status", response_model=JobDetail)
def update_job_status(job_id: str, payload: JobStatusUpdate, conn=Depends(get_db)):
    """Change the status of a job offer (published, closed, archived)."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE job_offers
                SET status = %s,
                    updated_at = NOW()
                WHERE job_id = %s
                RETURNING job_id, job_title, job_description, company_name,
                          location, contract_type, status, description_length,
                          created_at, updated_at
                """,
                (payload.status, job_id),
            )
            updated = cur.fetchone()
        if not updated:
            conn.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Offre '{job_id}' introuvable.",
            )
        conn.commit()
    except HTTPException:
        raise
    except PsycopgError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors du changement de statut de l'offre.",
        )
    return updated
