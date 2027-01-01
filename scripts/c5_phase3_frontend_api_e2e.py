"""Real functional E2E test through Vite proxy (localhost:5173) -> FastAPI (8001) -> LangGraph -> Llama 3.1 8B."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://localhost:5173"


def main() -> None:
    # Wait briefly for uvicorn to finish startup
    for _ in range(20):
        try:
            r = httpx.get("http://127.0.0.1:8001/health", timeout=2.0)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)

    health = httpx.get(f"{BASE_URL}/health", timeout=10.0)
    a_health = httpx.get(f"{BASE_URL}/api/assistant/health", timeout=15.0)
    print("GET /health ->", health.status_code, health.text, flush=True)
    print("GET /api/assistant/health ->", a_health.status_code, a_health.text, flush=True)

    # Pre-warm Bilal search + Yassir CV analysis on uvicorn so Test 4 runs warm
    httpx.post(f"{BASE_URL}/api/search", json={"query": "Python", "limit": 1}, timeout=60.0)
    httpx.get(f"{BASE_URL}/api/candidates/cand_00001/analysis", timeout=30.0)

    tests = [
        ("T1_simple_conversation", "Bonjour, présente-moi tes fonctionnalités."),
        ("T2_list_jobs_postgres", "Donne-moi les offres d'emploi disponibles."),
        ("T3_get_job_00001", "Donne-moi les détails de job_00001."),
        (
            "T4_s4_search_and_analyze",
            "Trouve trois développeurs Python, puis analyse le CV du premier candidat.",
        ),
    ]

    results = []
    for tid, prompt in tests:
        t0 = time.perf_counter()
        r = httpx.post(
            f"{BASE_URL}/api/assistant/chat",
            json={"message": prompt, "history": []},
            timeout=240.0,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        data = r.json() if r.status_code == 200 else {"detail": r.text}
        row = {
            "test_id": tid,
            "prompt": prompt,
            "http_status": r.status_code,
            "elapsed_seconds": elapsed,
            "status": data.get("status"),
            "session_id": data.get("session_id"),
            "model": data.get("model"),
            "tool_calls_used": data.get("tool_calls_used", []),
            "sources": data.get("sources", []),
            "reply": data.get("reply", ""),
        }
        results.append(row)
        print(
            f"[{tid}] HTTP {r.status_code} | status={row['status']} | tools={row['tool_calls_used']} "
            f"| sources={len(row['sources'])} | {elapsed}s",
            flush=True,
        )

    out_path = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "c5_frontend_backend_e2e.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "base_url": BASE_URL,
                "health": health.json() if health.status_code == 200 else health.text,
                "assistant_health": a_health.json() if a_health.status_code == 200 else a_health.text,
                "tests": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved E2E results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
