import logging
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from psycopg import OperationalError

from backend.database import get_connection
from backend.routers.assistant import router as assistant_router
from backend.routers.interviews import router as interviews_router
from backend.routers.jobs import router as jobs_router
from backend.routers.matching import router as matching_router
from backend.routers.recommendations import router as recommendations_router
from backend.routers.search import router as search_router
from backend.routers.tracking import router as tracking_router

logger = logging.getLogger(__name__)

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

app.include_router(jobs_router)
app.include_router(tracking_router)
app.include_router(interviews_router)
app.include_router(search_router)
app.include_router(matching_router)
app.include_router(recommendations_router)
app.include_router(assistant_router)

try:
    from backend.routers.cv_analysis import router as cv_analysis_router

    app.include_router(cv_analysis_router)
except ImportError as exc:
    # e.g., when a platform security policy blocks spaCy native extensions on Windows
    logger.warning("cv_analysis router could not be loaded: %s", exc)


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
