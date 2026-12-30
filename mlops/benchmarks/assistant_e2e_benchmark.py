"""Phase 9 End-to-End Assistant System Benchmark (FastAPI -> Memory -> LangGraph -> Llama -> Tools)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

from fastapi.testclient import TestClient
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.main import app
from backend.routers.assistant import (
    get_assistant_agent,
    get_session_store,
    get_tracker,
)
from mlops.benchmarks.evaluator import percentile
from mlops.config import ROOT_DIR, config as mlops_config
from mlops.tracking import get_tracking_manager
from src.assistant.adapters.base import ToolAdapter
from src.assistant.adapters.registry import AdapterRegistry, create_default_registry
from src.assistant.agent import TalentFlowAgent
from src.assistant.memory import InMemorySessionStore, PostgresSessionStore
from src.assistant.tool_contracts import ToolResult


class _CsvReadOnlyJobAdapter(ToolAdapter):
    """Fallback read-only job adapter from processed CSV ONLY when Docker PG is stopped."""

    def __init__(self, tool_name: str, csv_path: Path) -> None:
        self.tool_name = tool_name
        self._rows: dict[str, dict[str, str]] = {}
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                self._rows[r["job_id"]] = r

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        if self.tool_name == "get_job":
            jid = arguments["job_id"]
            row = self._rows.get(jid)
            if not row:
                return ToolResult(tool_name="get_job", status="not_found", error_code="JOB_NOT_FOUND")
            desc = row["job_description"][:897] + ("..." if len(row["job_description"]) > 900 else "")
            return ToolResult(
                tool_name="get_job",
                status="ok",
                data={
                    "job_id": jid,
                    "job_title": row["job_title"],
                    "company_name": row["company_name"],
                    "job_description": desc,
                },
                sources=[{"type": "job", "id": jid}],
            )
        jobs = [
            {"job_id": r["job_id"], "job_title": r["job_title"], "company_name": r["company_name"]}
            for r in list(self._rows.values())[:10]
        ]
        return ToolResult(
            tool_name="list_jobs",
            status="ok",
            data={"total": len(self._rows), "returned": len(jobs), "jobs": jobs},
            sources=[{"type": "job", "id": j["job_id"]} for j in jobs],
        )


def _postgres_is_up() -> bool:
    try:
        from src.assistant.adapters.postgres_adapter import default_postgres_connection

        with default_postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True
    except Exception:
        return False


def run_e2e_benchmark(
    split: str,
    mode: str,
    allow_csv_fallback: bool = True,
) -> dict[str, Any]:
    """Run real FastAPI + LangGraph + Llama 3.1 8B system benchmark."""
    dataset_path = (
        mlops_config.datasets_dir / f"assistant_e2e_{split}.json"
    )
    scenarios = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    pg_up = _postgres_is_up()
    if pg_up:
        registry = create_default_registry()
        store = PostgresSessionStore()
        store.ensure_schema()
        db_mode = "postgres_live"
    elif allow_csv_fallback:
        csv_path = ROOT_DIR / "data" / "processed" / "job_descriptions" / "job_descriptions_clean.csv"
        registry = create_default_registry()
        registry.register(_CsvReadOnlyJobAdapter("get_job", csv_path))
        registry.register(_CsvReadOnlyJobAdapter("list_jobs", csv_path))
        store = InMemorySessionStore()
        db_mode = "csv_readonly_and_inmemory_fallback_pg_stopped"
    else:
        registry = create_default_registry()
        store = InMemorySessionStore()
        db_mode = "postgres_unavailable_no_fallback"

    optimized = mode == "optimized"
    agent = TalentFlowAgent(
        adapter_registry=registry,
        track_mlflow=False,
        fast_path_unavailable=optimized,
        fast_path_greetings=optimized,
        fast_path_factual_read=optimized,
    )
    tracker = get_tracking_manager()

    app.dependency_overrides[get_assistant_agent] = lambda: agent
    app.dependency_overrides[get_session_store] = lambda: store
    app.dependency_overrides[get_tracker] = lambda: tracker

    client = TestClient(app)
    results: list[dict[str, Any]] = []

    try:
        for idx, sc in enumerate(scenarios, start=1):
            print(f"[{idx}/{len(scenarios)}] {sc['id']} ({sc['category']}, mode={mode})...", flush=True)
            resp = client.post(
                "/api/assistant/chat",
                json={"message": sc["message"], "history": sc.get("history", [])},
                headers={"X-Recruiter-Id": sc["recruiter_id"]},
            )
            body = resp.json() if resp.status_code == 200 else {"detail": resp.text}

            http_ok = resp.status_code == sc["expected_http_status"]
            status_ok = body.get("status") == sc["expected_status"]
            tools_ok = body.get("tool_calls_used", []) == sc["expected_tools"]
            source_ok = True
            if sc.get("expected_source_id"):
                source_ok = any(
                    s.get("id") == sc["expected_source_id"]
                    for s in body.get("sources", [])
                )
            cand_ok = True
            if sc.get("expected_active_candidate"):
                cand_ok = body.get("active_candidate_id") == sc["expected_active_candidate"]

            passed = http_ok and status_ok and tools_ok and source_ok and cand_ok
            row = {
                "scenario_id": sc["id"],
                "category": sc["category"],
                "language": sc["language"],
                "passed": passed,
                "http_status": resp.status_code,
                "agent_status": body.get("status"),
                "tool_calls_used": body.get("tool_calls_used", []),
                "sources_count": len(body.get("sources", [])),
                "expect_unavailable_tool": sc["expect_unavailable_tool"],
                "latency_seconds": body.get("latency_seconds", 0.0),
                "warm_turn": idx > 1,
            }
            results.append(row)
            print(
                f"    passed={passed} | status={row['agent_status']} | "
                f"tools={row['tool_calls_used']} | lat={row['latency_seconds']}s",
                flush=True,
            )
    finally:
        app.dependency_overrides.clear()

    latencies = [r["latency_seconds"] for r in results]
    warm_latencies = [r["latency_seconds"] for r in results if r["warm_turn"]]
    pass_rate = round(sum(1 for r in results if r["passed"]) / len(results), 4)
    metrics = {
        "total_scenarios": len(results),
        "pass_rate": pass_rate,
        "average_latency_seconds": round(statistics.mean(latencies), 3),
        "median_latency_seconds": round(statistics.median(latencies), 3),
        "p95_latency_seconds": percentile(latencies, 95),
        "warm_average_latency_seconds": (
            round(statistics.mean(warm_latencies), 3) if warm_latencies else None
        ),
        "cold_first_latency_seconds": latencies[0] if latencies else None,
    }

    mlflow_res = tracker.log_agent_run(
        metrics={
            "api_response_time_seconds": metrics["average_latency_seconds"],
            "agent_latency_seconds": metrics["average_latency_seconds"],
            "task_success_rate": pass_rate,
            "total_scenarios": len(results),
        },
        model_name=agent.llm_manager.model_name,
        model_config=agent.config,
        status_label=f"phase9-{split}-{mode}",
    )

    out_dir = mlops_config.final_dir if split == "test" else mlops_config.runs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{ts}_phase9_e2e_{split}_{mode}.json"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "mode": mode,
        "db_mode": db_mode,
        "dataset_sha256": dataset_sha256,
        "metrics": metrics,
        "mlflow": mlflow_res,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    payload["output_path"] = str(out_path)
    return payload


def generate_before_after_chart(before_path: Path, after_path: Path) -> Path:
    b = json.loads(before_path.read_text(encoding="utf-8"))
    a = json.loads(after_path.read_text(encoding="utf-8"))

    labels = [r["scenario_id"] for r in b["results"]]
    b_lats = [r["latency_seconds"] for r in b["results"]]
    a_lats = [r["latency_seconds"] for r in a["results"]]

    x = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar([i - width / 2 for i in x], b_lats, width, label="Avant optimisation (baseline)", color="#ef4444")
    ax.bar([i + width / 2 for i in x], a_lats, width, label="Après optimisation (fast-paths + keep_alive)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Latence API (secondes)")
    ax.set_title("Phase 9 — Latence E2E avant vs après optimisation (Llama 3.1 8B CPU)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out = mlops_config.comparisons_dir / "phase9_assistant_optimization_latency.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 E2E Assistant Benchmark")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--mode", choices=["baseline", "optimized"], default="optimized")
    args = parser.parse_args()
    res = run_e2e_benchmark(split=args.split, mode=args.mode)
    print("\nSUMMARY:", json.dumps(res["metrics"], indent=2))
    print("MLFLOW:", json.dumps(res["mlflow"]))
    print("SAVED:", res["output_path"])


if __name__ == "__main__":
    main()
