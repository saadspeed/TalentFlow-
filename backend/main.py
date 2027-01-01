
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from psycopg import OperationalError

from backend.database import get_connection
from backend.routers.assistant import router as assistant_router
from backend.routers.cv_analysis import router as cv_analysis_router
from backend.routers.search import router as search_router

app = FastAPI(
    title="TalentFlow AI API",
    description="Backend de la plateforme intelligente de recrutement",
    version="1.0.0"
)

_cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Recruiter-Id"],
)

app.include_router(assistant_router)
app.include_router(search_router)
app.include_router(cv_analysis_router)


@app.get("/")
def home():
    return {
        "project": "TalentFlow AI",
        "message": "API is running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return {"status": "healthy", "database": "connected"}
    except OperationalError:
        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )


@app.get("/api/candidates")
def get_candidates(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM candidates")
            total = cur.fetchone()["total"]

            cur.execute(
                """
                SELECT candidate_id, source_dataset, category
                FROM candidates
                ORDER BY candidate_id
                LIMIT %s OFFSET %s
                """,
                (limit, offset)
            )
            candidates = cur.fetchall()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": candidates
    }


@app.get("/api/jobs")
def get_jobs(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM job_offers")
            total = cur.fetchone()["total"]

            cur.execute(
                """
                SELECT job_id, job_title, company_name
                FROM job_offers
                ORDER BY job_id
                LIMIT %s OFFSET %s
                """,
                (limit, offset)
            )
            jobs = cur.fetchall()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": jobs
    }
