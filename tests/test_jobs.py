"""Automated tests for Module 1: Job Offers CRUD (isolated via rolled-back transactions)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.database import get_connection
from backend.main import app
from backend.routers.jobs import get_db


class _RollbackConnection:
    """Proxy connection that ignores commit() and rolls back at teardown."""

    def __init__(self, conn):
        self._conn = conn

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def commit(self):
        # Keep changes inside the open transaction so rollback() cleans up
        pass

    def rollback(self):
        self._conn.rollback()


@pytest.fixture()
def isolated_client():
    """FastAPI TestClient backed by a PostgreSQL transaction rolled back after each test."""
    with get_connection() as real_conn:
        proxy = _RollbackConnection(real_conn)

        def _override_get_db():
            yield proxy

        app.dependency_overrides[get_db] = _override_get_db
        try:
            with TestClient(app) as client:
                yield client, real_conn
        finally:
            app.dependency_overrides.clear()
            real_conn.rollback()
            # Reset sequence back to max existing numeric job_id so no gaps accumulate
            with real_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT setval(
                        'job_offers_id_seq',
                        GREATEST(
                            COALESCE(
                                (SELECT MAX(NULLIF(regexp_replace(job_id, '\\D', '', 'g'), '')::BIGINT) FROM job_offers),
                                0
                            ),
                            849
                        )
                    )
                    """
                )
            real_conn.commit()


def test_list_initial_849_jobs(isolated_client) -> None:
    client, _ = isolated_client
    res = client.get("/api/jobs?limit=10&offset=0")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 849
    assert len(body["data"]) == 10


def test_create_read_update_status_and_persistence(isolated_client) -> None:
    client, real_conn = isolated_client

    # 1. Create
    payload = {
        "job_title": "Développeur Backend Python",
        "company_name": "TalentFlow",
        "job_description": "Développement et maintenance des API FastAPI avec PostgreSQL.",
        "location": "Rabat",
        "contract_type": "CDI",
    }
    create_res = client.post("/api/jobs", json=payload)
    assert create_res.status_code == 201
    created = create_res.json()
    job_id = created["job_id"]
    assert job_id.startswith("job_")
    assert created["description_length"] == len(payload["job_description"])
    assert created["status"] == "published"

    # 2. Verify in PostgreSQL within the isolated transaction
    with real_conn.cursor() as cur:
        cur.execute("SELECT job_title, company_name FROM job_offers WHERE job_id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    assert row["job_title"] == payload["job_title"]

    # 3. Get details
    detail_res = client.get(f"/api/jobs/{job_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["job_description"] == payload["job_description"]

    # 4. Update title & description
    update_res = client.put(
        f"/api/jobs/{job_id}",
        json={
            "job_title": "Lead Backend Python",
            "company_name": "TalentFlow",
            "job_description": "Architecture et développement des microservices FastAPI.",
            "location": "Casablanca",
            "contract_type": "CDI",
        },
    )
    assert update_res.status_code == 200
    assert update_res.json()["job_title"] == "Lead Backend Python"

    # 5. Change status
    for next_status in ("closed", "archived", "published"):
        st_res = client.patch(f"/api/jobs/{job_id}/status", json={"status": next_status})
        assert st_res.status_code == 200
        assert st_res.json()["status"] == next_status

    # 6. Verify persistence via fresh GET
    refresh_res = client.get(f"/api/jobs/{job_id}")
    assert refresh_res.status_code == 200
    assert refresh_res.json()["job_title"] == "Lead Backend Python"
    assert refresh_res.json()["status"] == "published"


def test_validation_empty_fields_returns_422(isolated_client) -> None:
    client, _ = isolated_client
    res = client.post(
        "/api/jobs",
        json={
            "job_title": "   ",
            "company_name": "",
            "job_description": "trop court",
        },
    )
    assert res.status_code == 422


def test_nonexistent_job_returns_404(isolated_client) -> None:
    client, _ = isolated_client
    assert client.get("/api/jobs/job_99999").status_code == 404
    assert (
        client.patch("/api/jobs/job_99999/status", json={"status": "closed"}).status_code == 404
    )


def test_candidates_endpoint_no_regression(isolated_client) -> None:
    client, _ = isolated_client
    res = client.get("/api/candidates?limit=5&offset=0")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 2647
    assert len(body["data"]) == 5
