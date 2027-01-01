"""Automated tests for Module 8: Recruitment Tracking Pipeline (isolated via rollback)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.database import get_connection
from backend.main import app
from backend.routers.tracking import get_db as get_tracking_db


class _RollbackConnection:
    """Proxy connection that keeps work inside one transaction and rolls back on teardown."""

    def __init__(self, conn):
        self._conn = conn

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def commit(self):
        pass

    def rollback(self):
        self._conn.rollback()


@pytest.fixture()
def isolated_tracking_client():
    """FastAPI TestClient backed by an isolated PostgreSQL transaction."""
    with get_connection() as real_conn:
        proxy = _RollbackConnection(real_conn)

        def _override_db():
            yield proxy

        app.dependency_overrides[get_tracking_db] = _override_db
        try:
            with TestClient(app) as client:
                yield client, real_conn
        finally:
            app.dependency_overrides.clear()
            real_conn.rollback()
            with real_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT setval(
                        'applications_id_seq',
                        GREATEST(
                            COALESCE(
                                (SELECT MAX(NULLIF(regexp_replace(application_id, '\\D', '', 'g'), '')::BIGINT) FROM applications),
                                0
                            ),
                            1
                        ),
                        EXISTS(SELECT 1 FROM applications)
                    )
                    """
                )
            real_conn.commit()


def _pick_unused_pair(real_conn) -> tuple[str, str]:
    """Select an existing (candidate_id, job_id) pair not yet present in applications."""
    with real_conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.candidate_id, j.job_id
            FROM candidates c
            CROSS JOIN job_offers j
            WHERE NOT EXISTS (
                SELECT 1 FROM applications a
                WHERE a.candidate_id = c.candidate_id AND a.job_id = j.job_id
            )
            ORDER BY c.candidate_id, j.job_id
            LIMIT 1
            """
        )
        row = cur.fetchone()
    assert row is not None, "No unused (candidate_id, job_id) pair available for test."
    return str(row["candidate_id"]), str(row["job_id"])


def test_create_application_and_pg_persistence(isolated_tracking_client) -> None:
    client, real_conn = isolated_tracking_client
    cand_id, job_id = _pick_unused_pair(real_conn)
    res = client.post(
        "/api/tracking",
        json={"candidate_id": cand_id, "job_id": job_id},
    )
    assert res.status_code == 201
    created = res.json()
    app_id = created["application_id"]
    assert app_id.startswith("app_")
    assert created["stage"] == "received"
    assert created["candidate_id"] == cand_id
    assert created["job_id"] == job_id

    with real_conn.cursor() as cur:
        cur.execute("SELECT stage FROM applications WHERE application_id = %s", (app_id,))
        row = cur.fetchone()
    assert row is not None
    assert row["stage"] == "received"


def test_duplicate_application_returns_409(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    first = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_00002", "job_id": "job_00001"},
    )
    assert first.status_code == 201

    dup = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_00002", "job_id": "job_00001"},
    )
    assert dup.status_code == 409


def test_nonexistent_candidate_or_job_returns_404(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    bad_cand = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_999999", "job_id": "job_00001"},
    )
    assert bad_cand.status_code == 404

    bad_job = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_00001", "job_id": "job_999999"},
    )
    assert bad_job.status_code == 404


def test_list_and_filter_applications(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    client.post("/api/tracking", json={"candidate_id": "cand_00003", "job_id": "job_00001"})
    client.post("/api/tracking", json={"candidate_id": "cand_00004", "job_id": "job_00002"})

    by_job = client.get("/api/tracking?job_id=job_00001&search=cand_00003")
    assert by_job.status_code == 200
    body = by_job.json()
    assert body["total"] >= 1
    assert any(a["candidate_id"] == "cand_00003" for a in body["applications"])


def test_stage_transitions_and_history(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    create_res = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_00005", "job_id": "job_00001"},
    )
    assert create_res.status_code == 201
    app_id = create_res.json()["application_id"]

    for next_stage in ("prescreening", "hr_interview", "tech_interview", "decision"):
        patch_res = client.patch(f"/api/tracking/{app_id}", json={"stage": next_stage})
        assert patch_res.status_code == 200
        assert patch_res.json()["stage"] == next_stage

    hist_res = client.get(f"/api/tracking/{app_id}/history")
    assert hist_res.status_code == 200
    history = hist_res.json()["history"]
    assert len(history) == 5
    assert [
        (h["previous_stage"], h["new_stage"]) for h in history
    ] == [
        (None, "received"),
        ("received", "prescreening"),
        ("prescreening", "hr_interview"),
        ("hr_interview", "tech_interview"),
        ("tech_interview", "decision"),
    ]


def test_invalid_stage_returns_422(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    create_res = client.post(
        "/api/tracking",
        json={"candidate_id": "cand_00006", "job_id": "job_00001"},
    )
    app_id = create_res.json()["application_id"]
    bad = client.patch(f"/api/tracking/{app_id}", json={"stage": "invalid_stage"})
    assert bad.status_code == 422


def test_jobs_and_candidates_no_regression(isolated_tracking_client) -> None:
    client, _ = isolated_tracking_client
    jobs_res = client.get("/api/jobs?limit=5&offset=0")
    cand_res = client.get("/api/candidates?limit=5&offset=0")
    assert jobs_res.status_code == 200
    assert jobs_res.json()["total"] >= 849
    assert cand_res.status_code == 200
    assert cand_res.json()["total"] == 2647
