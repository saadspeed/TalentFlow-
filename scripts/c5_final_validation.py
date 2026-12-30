"""Real end-to-end progressive validation suite (Tests A, B, C, D) for C5 finalization."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.main import app
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)


def main() -> None:
    client = TestClient(app)

    print("=== TEST A: CONNEXIONS ===", flush=True)
    print("GET /health:", client.get("/health").json(), flush=True)
    print(
        "GET /api/candidates?limit=1 -> total:",
        client.get("/api/candidates?limit=1").json()["total"],
        flush=True,
    )
    print(
        "GET /api/jobs?limit=1 -> total:",
        client.get("/api/jobs?limit=1").json()["total"],
        flush=True,
    )
    health = client.get("/api/assistant/health").json()
    print("GET /api/assistant/health:", json.dumps(health, ensure_ascii=False), flush=True)
    assert health["status"] == "ready"
    assert health["ollama_available"] is True
    assert health["postgres_available"] is True

    print("\n=== TEST B: OUTILS POSTGRESQL REELS ===", flush=True)
    r_list = PostgresListJobsAdapter().execute({})
    r_get = PostgresGetJobAdapter().execute({"job_id": "job_00001"})
    print(
        f"list_jobs -> status={r_list.status}, total={r_list.data['total']}, returned={r_list.data['returned']}",
        flush=True,
    )
    print(
        f"get_job(job_00001) -> status={r_get.status}, title={r_get.data['job_title']!r}, company={r_get.data['company_name']!r}",
        flush=True,
    )

    print("\n=== TEST C: AGENT REEL VIA FASTAPI (/api/assistant/chat) ===", flush=True)
    for label, msg in [
        ("C1_bonjour", "Bonjour"),
        ("C2_list_jobs", "Liste les offres d'emploi disponibles."),
        ("C3_get_job", "Donne-moi les détails de job_00001."),
        ("C4_unavailable_cv", "Analyse cand_02233."),
    ]:
        resp = client.post(
            "/api/assistant/chat",
            json={"message": msg},
            headers={"X-Recruiter-Id": "final_val"},
        )
        assert resp.status_code == 200, resp.text
        b = resp.json()
        print(
            f"{label}: status={b['status']} | tools={b['tool_calls_used']} | "
            f"sources={len(b['sources'])} | lat={b['latency_seconds']}s | "
            f"reply={b['reply'][:150]!r}",
            flush=True,
        )
        client.delete(
            f"/api/assistant/sessions/{b['session_id']}",
            headers={"X-Recruiter-Id": "final_val"},
        )

    print("\n=== TEST D: MEMOIRE MULTI-TOURS REELLE (POSTGRESQL) ===", flush=True)
    r_d1 = client.post(
        "/api/assistant/chat",
        json={"message": "Nous travaillons sur job_00001."},
        headers={"X-Recruiter-Id": "final_val"},
    )
    assert r_d1.status_code == 200, r_d1.text
    d1 = r_d1.json()
    sid = d1["session_id"]
    print(
        f"D1: status={d1['status']} | active_job={d1['active_job_id']} | "
        f"tools={d1['tool_calls_used']} | lat={d1['latency_seconds']}s",
        flush=True,
    )

    r_d2 = client.post(
        "/api/assistant/chat",
        json={"message": "Donne-moi ses détails.", "session_id": sid},
        headers={"X-Recruiter-Id": "final_val"},
    )
    assert r_d2.status_code == 200, r_d2.text
    d2 = r_d2.json()
    print(
        f"D2: status={d2['status']} | tools={d2['tool_calls_used']} | "
        f"sources={d2['sources']} | active_job={d2['active_job_id']} | "
        f"lat={d2['latency_seconds']}s | reply={d2['reply'][:150]!r}",
        flush=True,
    )
    client.delete(
        f"/api/assistant/sessions/{sid}",
        headers={"X-Recruiter-Id": "final_val"},
    )
    print("\nALL_REAL_TESTS_DONE", flush=True)


if __name__ == "__main__":
    main()
