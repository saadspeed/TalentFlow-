"""Live validation of create_default_registry() against a real uvicorn FastAPI server.

Starts uvicorn on 127.0.0.1:8001, sets TALENTFLOW_INTERNAL_API_URL=http://127.0.0.1:8001,
verifies automatic discovery via create_default_registry(), tests all 4 real tools
(get_job, list_jobs, search_candidates, analyze_cv), and executes real S4 on Llama 3.1 8B.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _wait_for_server(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"FastAPI server at {base_url} did not become healthy within {timeout_s}s")


def main() -> None:
    base_url = "http://127.0.0.1:8001"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_server(base_url, timeout_s=30.0)

        # Configure environment for automatic default registry discovery (zero manual injection)
        os.environ["TALENTFLOW_INTERNAL_API_URL"] = base_url
        os.environ["TALENTFLOW_ENABLED_HTTP_TOOLS"] = ""

        from src.assistant.adapters.registry import create_default_registry
        from src.assistant.agent import TalentFlowAgent
        from src.assistant.config import AssistantConfig

        registry = create_default_registry()
        statuses = registry.list_statuses()
        print("DEFAULT_REGISTRY_STATUSES:", json.dumps(statuses, indent=2), flush=True)

        # 1. Test all 4 connected real tools directly via default registry
        t0 = time.perf_counter()
        res_list = registry.execute("list_jobs", {"limit": 3, "offset": 0})
        t_list = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        res_job = registry.execute("get_job", {"job_id": "job_00001"})
        t_job = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        res_search = registry.execute(
            "search_candidates",
            {"query": "développeur Python", "filters": {}, "top_k": 3},
        )
        t_search = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        res_cv = registry.execute("analyze_cv", {"candidate_id": "cand_02233"})
        t_cv = round(time.perf_counter() - t0, 3)

        direct_tools = {
            "list_jobs": {
                "status": res_list.status,
                "latency_s": t_list,
                "total": (res_list.data or {}).get("total") if isinstance(res_list.data, dict) else None,
            },
            "get_job": {
                "status": res_job.status,
                "latency_s": t_job,
                "job_title": (res_job.data or {}).get("job_title") if isinstance(res_job.data, dict) else None,
            },
            "search_candidates": {
                "status": res_search.status,
                "latency_s": t_search,
                "total": (res_search.data or {}).get("total") if isinstance(res_search.data, dict) else None,
                "top_ids": [
                    r.get("candidate_id")
                    for r in ((res_search.data or {}).get("results") or [])
                ]
                if isinstance(res_search.data, dict)
                else [],
            },
            "analyze_cv": {
                "status": res_cv.status,
                "latency_s": t_cv,
                "skills_count": len((res_cv.data or {}).get("skills") or [])
                if isinstance(res_cv.data, dict)
                else 0,
            },
        }
        print("DIRECT_TOOLS:", json.dumps(direct_tools, indent=2, ensure_ascii=False), flush=True)

        # 2. Real S4 via default registry (zero manual adapter injection)
        cfg = AssistantConfig(
            model_name="llama3.1:8b",
            temperature=0.0,
            num_ctx=2048,
            num_predict=256,
            num_thread=6,
            seed=42,
            timeout=180,
            max_tool_calls=5,
        )
        agent = TalentFlowAgent(
            adapter_registry=registry,
            config_override=cfg,
            track_mlflow=True,
            agent_timeout_seconds=240.0,
        )
        prompt = "Trouve trois développeurs Python, puis analyse le CV du premier candidat."
        resp = agent.invoke(prompt)

        search_res = next(
            (x for x in resp.tool_results if x.get("tool_name") == "search_candidates"),
            {},
        )
        cv_res = next(
            (x for x in resp.tool_results if x.get("tool_name") == "analyze_cv"),
            {},
        )
        rows = (search_res.get("data") or {}).get("results") or []
        first_search_id = rows[0].get("candidate_id") if rows else None
        analyzed_id = (cv_res.get("data") or {}).get("candidate_id")
        all_3_in_reply = all(
            str(row.get("candidate_id")) in resp.reply for row in rows
        ) and len(rows) == 3

        payload = {
            "base_url": base_url,
            "default_registry_statuses": statuses,
            "direct_tools": direct_tools,
            "s4_real": {
                "prompt": prompt,
                "status": resp.status,
                "tool_calls_used": resp.tool_calls_used,
                "first_search_candidate_id": first_search_id,
                "analyzed_candidate_id": analyzed_id,
                "exact_id_match": bool(first_search_id and first_search_id == analyzed_id),
                "all_3_candidates_in_reply": all_3_in_reply,
                "active_candidate_id": resp.active_candidate_id,
                "sources": resp.sources,
                "latency_seconds": resp.latency_seconds,
                "timing_breakdown": resp.timing_breakdown,
                "mlflow_run_id": resp.mlflow_run_id,
                "reply": resp.reply,
            },
        }
        out_path = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "c5_default_registry_real_validation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[S4_DEFAULT_REGISTRY] status={resp.status} | tools={resp.tool_calls_used} | "
            f"first={first_search_id} | analyzed={analyzed_id} | EXACT={payload['s4_real']['exact_id_match']} | "
            f"ALL_3_IN_REPLY={all_3_in_reply} | latency={resp.latency_seconds}s | mlflow={resp.mlflow_run_id}",
            flush=True,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()


if __name__ == "__main__":
    main()
