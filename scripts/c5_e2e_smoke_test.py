"""End-to-end integration smoke test for C5 Phases 5, 6, and 7.

Tests real FastAPI + real Llama 3.1 8B (Ollama) + real PostgreSQL + real MLflow.
Separated from offline unit tests (`tests/c5/`).
"""

from __future__ import annotations

import json
import sqlite3

from fastapi.testclient import TestClient

from backend.main import app


def main() -> None:
    client = TestClient(app)

    # 0. Existing teammate route still works
    r_jobs = client.get("/api/jobs?limit=2")
    assert r_jobs.status_code == 200 and r_jobs.json()["total"] == 849
    print("EXISTING_ROUTE_JOBS_OK:", r_jobs.json()["total"], flush=True)

    # 1. Real assistant health
    r_health = client.get("/api/assistant/health")
    print("HEALTH:", json.dumps(r_health.json(), ensure_ascii=False), flush=True)
    assert r_health.status_code == 200 and r_health.json()["status"] == "ready"

    # 2. Real E2E Turn 1: get_job on real PostgreSQL + real Llama 3.1 8B + real MLflow
    r1 = client.post(
        "/api/assistant/chat",
        json={"message": "Donne-moi les informations sur l'offre job_00001."},
        headers={"X-Recruiter-Id": "e2e_alice"},
    )
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    print(
        "TURN1_GET_JOB:",
        json.dumps(
            {k: (v[:160] if k == "reply" else v) for k, v in b1.items()},
            ensure_ascii=False,
        ),
        flush=True,
    )

    # 3. Real E2E Turn 2 (resumed session): unavailable tool fast-path (1 inference!)
    sid = b1["session_id"]
    r2 = client.post(
        "/api/assistant/chat",
        json={"message": "Analyse le CV du candidat cand_00001.", "session_id": sid},
        headers={"X-Recruiter-Id": "e2e_alice"},
    )
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    print(
        "TURN2_UNAVAIL_FASTPATH:",
        json.dumps(
            {k: (v[:160] if k == "reply" else v) for k, v in b2.items()},
            ensure_ascii=False,
        ),
        flush=True,
    )

    # 4. Cross-user session isolation check -> 403
    r_hijack = client.post(
        "/api/assistant/chat",
        json={"message": "Bonjour", "session_id": sid},
        headers={"X-Recruiter-Id": "e2e_bob"},
    )
    assert r_hijack.status_code == 403
    print("CROSS_USER_ISOLATION_403_OK", flush=True)

    # 5. Cleanup session
    r_del = client.delete(
        f"/api/assistant/sessions/{sid}",
        headers={"X-Recruiter-Id": "e2e_alice"},
    )
    assert r_del.status_code == 200 and r_del.json()["deleted"] is True
    print("SESSION_CLEANUP_OK", flush=True)

    # 6. Verify real MLflow agent runs in mlflow.db
    conn = sqlite3.connect("file:mlflow.db?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute(
        "SELECT experiment_id, name FROM experiments WHERE name = 'TalentFlow-C5-Agent'"
    )
    exp = cur.fetchone()
    print("MLFLOW_AGENT_EXP:", exp, flush=True)
    if exp:
        cur.execute(
            "SELECT run_uuid, name, status FROM runs WHERE experiment_id = ? "
            "ORDER BY start_time DESC LIMIT 5",
            (exp[0],),
        )
        print("MLFLOW_AGENT_RUNS:", cur.fetchall(), flush=True)
    conn.close()


if __name__ == "__main__":
    main()
