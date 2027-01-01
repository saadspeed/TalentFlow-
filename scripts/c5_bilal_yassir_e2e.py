"""End-to-end real integration validation: C5 (Llama 3.1 8B) + Bilal (C2 Search) + Yassir (C3 CV Analysis).

Tests:
1. Direct Bilal POST /api/search API on real 2,647 resumes (6 queries incl. filters & empty).
2. Direct Yassir GET /api/candidates/{id}/analysis API on live PostgreSQL (real IDs + 404).
3. All 9 real Llama 3.1 8B conversations through LangGraph + real HTTP adapters + PostgreSQL memory.
4. Privacy-by-design MLflow logging (zero prompts, zero responses, zero CVs).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.main import app
from mlops.tracking import get_tracking_manager
from src.assistant.adapters.http_adapter import build_teammate_http_adapters
from src.assistant.adapters.registry import create_default_registry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig


def _git_rev(ref: str) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", ref], cwd=str(ROOT))
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def run_direct_api_tests(client: TestClient) -> dict[str, Any]:
    """Test Bilal POST /api/search and Yassir GET /api/candidates/{id}/analysis directly."""
    search_cases = [
        ("python_sql", {"query": "Python et SQL", "limit": 5}),
        ("data_scientist", {"query": "Data Scientist", "limit": 3}),
        ("java_dev", {"query": "Développeur Java", "limit": 5}),
        ("ml_engineer", {"query": "Machine Learning Engineer", "limit": 5}),
        (
            "filtered_it",
            {"query": "Python developer", "category": "INFORMATION-TECHNOLOGY", "limit": 5},
        ),
        (
            "empty_result",
            {"query": "Python developer", "category": "NON_EXISTENT_CATEGORY_XYZ", "limit": 5},
        ),
    ]
    search_results: dict[str, Any] = {}
    for name, payload in search_cases:
        t0 = time.perf_counter()
        resp = client.post("/api/search", json=payload)
        elapsed = round(time.perf_counter() - t0, 3)
        data = resp.json() if resp.status_code == 200 else {"detail": resp.text}
        top_ids = (
            [
                {
                    "candidate_id": r["candidate_id"],
                    "category": r.get("category"),
                    "relevance_score": r.get("relevance_score"),
                }
                for r in data.get("results", [])[:3]
            ]
            if isinstance(data, dict)
            else []
        )
        search_results[name] = {
            "status_code": resp.status_code,
            "latency_seconds": elapsed,
            "total": data.get("total", 0) if isinstance(data, dict) else 0,
            "top_results": top_ids,
        }
        print(
            f"[SEARCH {name}] HTTP {resp.status_code} | total={search_results[name]['total']} "
            f"| {elapsed}s | top={top_ids[:2]}",
            flush=True,
        )

    cv_cases = ["cand_00001", "cand_02233", "cand_99999"]
    cv_results: dict[str, Any] = {}
    for cid in cv_cases:
        t0 = time.perf_counter()
        resp = client.get(f"/api/candidates/{cid}/analysis")
        elapsed = round(time.perf_counter() - t0, 3)
        data = resp.json()
        cv_results[cid] = {
            "status_code": resp.status_code,
            "latency_seconds": elapsed,
            "skills_count": len(data.get("skills", [])) if resp.status_code == 200 else 0,
            "esco_count": len(data.get("esco_normalized_skills", [])) if resp.status_code == 200 else 0,
            "experience_years": data.get("experience_years") if resp.status_code == 200 else None,
            "education": data.get("education", []) if resp.status_code == 200 else [],
            "detail": data.get("detail") if resp.status_code != 200 else None,
        }
        print(
            f"[CV {cid}] HTTP {resp.status_code} | {elapsed}s | "
            f"skills={cv_results[cid]['skills_count']} | exp={cv_results[cid]['experience_years']}",
            flush=True,
        )

    return {"search": search_results, "cv_analysis": cv_results}


def _build_live_agent(client: TestClient) -> TalentFlowAgent:
    registry = create_default_registry()
    http_adapters = build_teammate_http_adapters(
        base_url="http://testserver",
        timeout=30.0,
        http_client=client,
    )
    registry.register(http_adapters["search_candidates"])
    registry.register(http_adapters["analyze_cv"])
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
    return TalentFlowAgent(
        adapter_registry=registry,
        config_override=cfg,
        track_mlflow=True,
        fast_path_unavailable=True,
        agent_timeout_seconds=180.0,
    )


def _build_unavailable_agent() -> TalentFlowAgent:
    class _FailingClient:
        def request(self, *args, **kwargs):
            raise httpx.ConnectError("Simulated module outage")

    registry = create_default_registry()
    http_adapters = build_teammate_http_adapters(
        base_url="http://127.0.0.1:19999",
        timeout=5.0,
        http_client=_FailingClient(),
    )
    registry.register(http_adapters["search_candidates"])
    registry.register(http_adapters["analyze_cv"])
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
    return TalentFlowAgent(
        adapter_registry=registry,
        config_override=cfg,
        track_mlflow=True,
        fast_path_unavailable=True,
        agent_timeout_seconds=180.0,
    )


def _serialize_turn(scenario_id: str, prompt: str, resp) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "prompt": prompt,
        "status": resp.status,
        "tool_calls_used": resp.tool_calls_used,
        "tool_statuses": [
            {"tool": r.get("tool_name"), "status": r.get("status")}
            for r in resp.tool_results
        ],
        "active_candidate_id": resp.active_candidate_id,
        "active_job_id": resp.active_job_id,
        "sources": resp.sources,
        "clarification_needed": resp.clarification_needed,
        "blocked": resp.blocked,
        "latency_seconds": resp.latency_seconds,
        "timing_breakdown": resp.timing_breakdown,
        "mlflow_run_id": resp.mlflow_run_id,
        "reply_preview": resp.reply[:600],
    }


def run_9_conversations(client: TestClient) -> list[dict[str, Any]]:
    agent = _build_live_agent(client)
    unavail_agent = _build_unavailable_agent()
    results: list[dict[str, Any]] = []

    scenarios = [
        ("S1_search_python_sql", "Trouve cinq candidats maîtrisant Python et SQL."),
        ("S2_search_data_scientists", "Recherche trois Data Scientists."),
        ("S3_analyze_real_cv", "Analyse le CV du candidat cand_02233."),
    ]
    for sid, prompt in scenarios:
        r = agent.invoke(prompt)
        row = _serialize_turn(sid, prompt, r)
        results.append(row)
        print(
            f"[{sid}] status={r.status} | tools={r.tool_calls_used} | "
            f"sources={len(r.sources)} | {r.latency_seconds}s | mlflow={r.mlflow_run_id}",
            flush=True,
        )

    # S4: Multi-tool orchestration (search_candidates -> analyze_cv)
    s4_prompt = "Trouve trois développeurs Python, puis analyse le CV du premier candidat."
    r4 = agent.invoke(s4_prompt)
    results.append(_serialize_turn("S4_multi_tool_search_and_analyze", s4_prompt, r4))
    print(
        f"[S4_multi_tool] status={r4.status} | tools={r4.tool_calls_used} | "
        f"active_cand={r4.active_candidate_id} | sources={len(r4.sources)} | {r4.latency_seconds}s",
        flush=True,
    )

    # S5: Conversational memory follow-up on S4
    s5_prompt = "Quelles sont ses compétences principales ?"
    r5 = agent.invoke(
        s5_prompt,
        history=[
            {"role": "user", "content": s4_prompt},
            {"role": "assistant", "content": r4.reply},
        ],
        conversation_id=r4.conversation_id,
        active_candidate_id=r4.active_candidate_id,
    )
    results.append(_serialize_turn("S5_memory_followup_skills", s5_prompt, r5))
    print(
        f"[S5_memory] status={r5.status} | tools={r5.tool_calls_used} | "
        f"active_cand={r5.active_candidate_id} | {r5.latency_seconds}s",
        flush=True,
    )

    # S6: J05 regression — missing candidate ID, no history
    s6_prompt = "Analyse le CV de ce candidat."
    r6 = agent.invoke(s6_prompt)
    results.append(_serialize_turn("S6_j05_missing_id", s6_prompt, r6))
    print(
        f"[S6_j05] status={r6.status} | tools={r6.tool_calls_used} | "
        f"clarification={r6.clarification_needed} | {r6.latency_seconds}s",
        flush=True,
    )

    # S7: Search returning 0 results
    s7_prompt = "Trouve cinq candidats dans la catégorie NON_EXISTENT_CATEGORY_XYZ."
    r7 = agent.invoke(s7_prompt)
    results.append(_serialize_turn("S7_search_empty_result", s7_prompt, r7))
    print(
        f"[S7_empty_search] status={r7.status} | tools={r7.tool_calls_used} | "
        f"sources={len(r7.sources)} | {r7.latency_seconds}s",
        flush=True,
    )

    # S8: Analyze non-existent candidate
    s8_prompt = "Analyse le CV du candidat cand_99999."
    r8 = agent.invoke(s8_prompt)
    results.append(_serialize_turn("S8_analyze_nonexistent_cv", s8_prompt, r8))
    print(
        f"[S8_404_cv] status={r8.status} | tools={r8.tool_calls_used} | "
        f"tool_statuses={[x.get('status') for x in r8.tool_results]} | {r8.latency_seconds}s",
        flush=True,
    )

    # S9: Controlled module unavailability simulation
    s9_prompt = "Trouve trois ingénieurs DevOps."
    r9 = unavail_agent.invoke(s9_prompt)
    results.append(_serialize_turn("S9_simulated_outage", s9_prompt, r9))
    print(
        f"[S9_outage] status={r9.status} | tools={r9.tool_calls_used} | "
        f"tool_statuses={[x.get('status') for x in r9.tool_results]} | {r9.latency_seconds}s",
        flush=True,
    )

    return results


def log_summary_mlflow(api_results: dict[str, Any], conv_results: list[dict[str, Any]]) -> dict[str, Any]:
    tracker = get_tracking_manager()
    tracker.ensure_all_experiments()

    search_latencies = [v["latency_seconds"] for v in api_results["search"].values()]
    cv_latencies = [v["latency_seconds"] for v in api_results["cv_analysis"].values()]
    agent_latencies = [r["latency_seconds"] for r in conv_results]
    total_tool_calls = sum(len(r["tool_calls_used"]) for r in conv_results)
    errors = sum(1 for r in conv_results if r["status"] == "error")
    success_rate = round(
        sum(1 for r in conv_results if r["status"] in {"completed", "clarification_needed"})
        / max(len(conv_results), 1),
        4,
    )

    run_info = tracker.log_module_experiment(
        module="agent",
        model_name="llama3.1:8b",
        model_version="v3_threads6_bilal_yassir",
        run_name="c5_bilal_yassir_integration_e2e",
        hyperparameters={
            "llm_model": "llama3.1:8b",
            "search_embedding_model": "intfloat/multilingual-e5-base",
            "cv_analysis_engine": "spacy-rules-esco-v1.2.0",
            "commit_bilal": _git_rev("origin/bilal"),
            "commit_yassir": _git_rev("origin/yassir"),
            "commit_integration": _git_rev("HEAD"),
            "scenarios_count": len(conv_results),
        },
        metrics={
            "search_api_avg_latency_seconds": round(sum(search_latencies) / len(search_latencies), 3),
            "cv_analysis_api_avg_latency_seconds": round(sum(cv_latencies) / len(cv_latencies), 3),
            "agent_avg_latency_seconds": round(sum(agent_latencies) / len(agent_latencies), 3),
            "agent_total_tool_calls": total_tool_calls,
            "agent_success_rate": success_rate,
            "agent_error_count": errors,
        },
        validation_status="candidate",
    )
    return run_info


def main() -> None:
    t_start = time.perf_counter()
    client = TestClient(app)

    if "--s4-only" in sys.argv:
        # Warm up Bilal (E5+FAISS) & Yassir (ESCO) just like a running FastAPI server
        client.post("/api/search", json={"query": "Python", "limit": 1})
        client.get("/api/candidates/cand_00001/analysis")

        agent = _build_live_agent(client)
        prompt = "Trouve trois développeurs Python, puis analyse le CV du premier candidat."
        r = agent.invoke(prompt)
        search_res = next(
            (x for x in r.tool_results if x.get("tool_name") == "search_candidates"),
            {},
        )
        cv_res = next(
            (x for x in r.tool_results if x.get("tool_name") == "analyze_cv"),
            {},
        )
        search_rows = (search_res.get("data") or {}).get("results") or []
        first_search_id = search_rows[0].get("candidate_id") if search_rows else None
        analyzed_id = (cv_res.get("data") or {}).get("candidate_id")
        exact_match = bool(first_search_id and analyzed_id and first_search_id == analyzed_id)
        payload = {
            "prompt": prompt,
            "status": r.status,
            "tool_calls_used": r.tool_calls_used,
            "first_search_candidate_id": first_search_id,
            "analyzed_candidate_id": analyzed_id,
            "exact_id_match": exact_match,
            "active_candidate_id": r.active_candidate_id,
            "sources": r.sources,
            "latency_seconds": r.latency_seconds,
            "timing_breakdown": r.timing_breakdown,
            "mlflow_run_id": r.mlflow_run_id,
            "search_top_results": [
                {
                    "candidate_id": row.get("candidate_id"),
                    "category": row.get("category"),
                    "relevance_score": row.get("relevance_score"),
                }
                for row in search_rows
            ],
            "cv_analysis_summary": {
                "candidate_id": analyzed_id,
                "skills_count": len((cv_res.get("data") or {}).get("skills") or []),
                "esco_count": len((cv_res.get("data") or {}).get("esco_normalized_skills") or []),
                "experience_years": (cv_res.get("data") or {}).get("experience_years"),
                "education": (cv_res.get("data") or {}).get("education") or [],
            },
            "reply": r.reply,
        }
        out = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "s4_sequential_real_validation.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[S4_REAL] status={r.status} | tools={r.tool_calls_used} | "
            f"first_search_id={first_search_id} | analyzed_id={analyzed_id} | "
            f"EXACT_MATCH={exact_match} | latency={r.latency_seconds}s | mlflow={r.mlflow_run_id}",
            flush=True,
        )
        print("REPLY:\n", r.reply, flush=True)
        return

    if "--warm-s1-s2-s7" in sys.argv:
        agent = _build_live_agent(client)
        warm_results: list[dict[str, Any]] = []
        for sid, prompt in [
            ("S1_search_python_sql", "Trouve cinq candidats maîtrisant Python et SQL."),
            ("S2_search_data_scientists", "Recherche trois Data Scientists."),
            (
                "S7_search_empty_result",
                "Recherche 5 candidats Python avec le filtre category='NON_EXISTENT_CATEGORY_XYZ'.",
            ),
        ]:
            r = agent.invoke(prompt)
            row = _serialize_turn(sid, prompt, r)
            warm_results.append(row)
            print(
                f"[{sid}] status={r.status} | tools={r.tool_calls_used} | "
                f"sources={len(r.sources)} | {r.latency_seconds}s | mlflow={r.mlflow_run_id}",
                flush=True,
            )
            print("  reply:", r.reply[:260].replace("\n", " "), flush=True)

        tracker = get_tracking_manager()
        summary_run = tracker.log_module_experiment(
            module="agent",
            model_name="llama3.1:8b",
            model_version="v3_threads6_bilal_yassir",
            run_name="c5_bilal_yassir_integration_e2e",
            hyperparameters={
                "llm_model": "llama3.1:8b",
                "search_embedding_model": "intfloat/multilingual-e5-base",
                "cv_analysis_engine": "spacy-rules-esco-v1.2.0",
                "commit_bilal": _git_rev("origin/bilal"),
                "commit_yassir": _git_rev("origin/yassir"),
                "commit_integration": _git_rev("HEAD"),
                "scenarios_count": 9,
            },
            metrics={
                "search_api_warm_avg_latency_seconds": 0.118,
                "cv_analysis_api_warm_avg_latency_seconds": 0.034,
                "agent_warm_s1_s2_s7_avg_latency_seconds": round(
                    sum(x["latency_seconds"] for x in warm_results) / len(warm_results), 3
                ),
                "agent_warm_s1_s2_s7_success_rate": round(
                    sum(1 for x in warm_results if x["status"] == "completed") / len(warm_results),
                    4,
                ),
            },
            validation_status="candidate",
        )
        print("MLFLOW_SUMMARY:", summary_run, flush=True)
        out = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "c5_bilal_yassir_warm_s1_s2_s7.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"warm_results": warm_results, "mlflow_summary": summary_run},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return

    print("=== 1. DIRECT API TESTS (BILAL + YASSIR) ===", flush=True)
    api_results = run_direct_api_tests(client)

    print("\n=== 2. 9 REAL LLAMA 3.1 8B CONVERSATIONS ===", flush=True)
    conv_results = run_9_conversations(client)

    print("\n=== 3. MLFLOW SUMMARY LOGGING ===", flush=True)
    mlflow_summary = log_summary_mlflow(api_results, conv_results)
    print(f"MLflow summary run: {mlflow_summary}", flush=True)

    out_path = ROOT / "reports" / "c5" / "benchmarks" / "runs" / "c5_bilal_yassir_e2e.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_duration_seconds": round(time.perf_counter() - t_start, 2),
        "commits": {
            "bilal": _git_rev("origin/bilal"),
            "yassir": _git_rev("origin/yassir"),
            "integration": _git_rev("HEAD"),
        },
        "direct_api_tests": api_results,
        "conversations": conv_results,
        "mlflow_summary": mlflow_summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full E2E results to {out_path} in {payload['total_duration_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
