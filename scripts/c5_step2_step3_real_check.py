"""Real Step 2 (Reda recommendations cold/warm) and Step 3 (Saad interview generation) validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.database import get_connection
from backend.main import app
from backend.services.interview_llm import InterviewLLMService


def main() -> None:
    out: dict = {}

    # STEP 3: Real 5-question interview generation with aligned llama3.1:8b CPU options (no DB write)
    print("=== STEP 3: INTERVIEW GENERATION (llama3.1:8b CPU) ===", flush=True)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT job_id, job_title, job_description, company_name FROM job_offers WHERE job_id = %s",
            ("job_00001",),
        )
        job = cur.fetchone()
        cur.execute(
            "SELECT candidate_id, category, resume_text FROM candidates WHERE candidate_id = %s",
            ("cand_02590",),
        )
        cand = cur.fetchone()

    svc = InterviewLLMService()
    t0 = time.perf_counter()
    try:
        interview = svc.generate_interview(
            context={
                "job_id": job["job_id"],
                "job_title": job["job_title"],
                "company_name": job["company_name"],
                "job_description": job["job_description"],
                "candidate_id": cand["candidate_id"],
                "category": cand["category"],
                "resume_text": cand["resume_text"],
            },
            interview_type="technical",
            language="fr",
            question_count=5,
        )
        dt = round(time.perf_counter() - t0, 3)
        total_q = sum(len(c["questions"]) for c in interview["categories"])
        out["step3_interview"] = {
            "status": "success",
            "latency_s": dt,
            "model_name": interview["model_name"],
            "total_questions": total_q,
            "categories": [c["name"] for c in interview["categories"]],
            "sample_question": interview["categories"][0]["questions"][0]["question"],
        }
        print(f"INTERVIEW_OK: {dt}s | model={interview['model_name']} | total_q={total_q}", flush=True)
    except Exception as exc:
        dt = round(time.perf_counter() - t0, 3)
        out["step3_interview"] = {
            "status": "error",
            "latency_s": dt,
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
        print(f"INTERVIEW_ERR: {dt}s | {type(exc).__name__}: {exc}", flush=True)

    # STEP 2: Real Reda recommendations (cold vs warm) + persistent cache check
    print("\n=== STEP 2: REDA RECOMMENDATIONS (job_00001, limit=3) ===", flush=True)
    client = TestClient(app)
    for label in ("cold", "warm"):
        t0 = time.perf_counter()
        resp = client.get("/api/recommendations/job_00001?limit=3")
        dt = round(time.perf_counter() - t0, 3)
        if resp.status_code == 200:
            data = resp.json()
            recs = [
                {
                    "rank": r.get("rank"),
                    "candidate_id": r.get("candidate_id"),
                    "category": r.get("category"),
                    "final_score": r.get("final_score"),
                }
                for r in data.get("recommendations", [])
            ]
            out[f"step2_recommendations_{label}"] = {
                "http_status": resp.status_code,
                "latency_s": dt,
                "total_candidates_evaluated": data.get("total_candidates_evaluated"),
                "recommendations": recs,
            }
            print(f"REC_{label.upper()}: HTTP 200 | {dt}s | eval={data.get('total_candidates_evaluated')} | top={recs}", flush=True)
        else:
            out[f"step2_recommendations_{label}"] = {
                "http_status": resp.status_code,
                "latency_s": dt,
                "detail": resp.text[:300],
            }
            print(f"REC_{label.upper()}: HTTP {resp.status_code} | {dt}s | {resp.text[:300]}", flush=True)

    cache_dir = ROOT / "models" / "matching_cache"
    cache_files = [
        {"name": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(cache_dir.glob("*"))
        if p.is_file()
    ]
    out["matching_cache_files"] = cache_files

    out_path = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "c5_step2_step3_real_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
