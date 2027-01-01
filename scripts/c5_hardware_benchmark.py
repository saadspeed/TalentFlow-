"""Reproducible hardware-aware benchmark for TalentFlow AI (llama3.1:8b via Ollama).

Performs REAL inference measurements (cold & warm) across compatible profiles
(ECO, BALANCED, and PERFORMANCE when a usable GPU is present), recording:
- load_duration_seconds (model load time from Ollama)
- prompt_eval_duration_seconds (proxy for TTFT / prefill time)
- total_duration_seconds, latency P50 & P95
- tokens_per_second
- CPU% and RAM% / available GB before & after
- success_rate, timeout_count, error_count

Never invents GPU results and never logs prompts, responses, or PII to MLflow.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import psutil

from mlops.tracking import get_tracking_manager
from src.hardware import detect_hardware, resolve_performance_config


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT_DIR / "reports" / "c5" / "C5_HARDWARE_BENCHMARK.json"

BENCH_PROMPT = (
    "List exactly 3 core technical skills for a Python Backend Developer "
    "in a concise bullet list (maximum 40 words)."
)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def _run_single_ollama_call(
    *,
    base_url: str,
    model: str,
    num_thread: int,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
    timeout: float,
) -> dict[str, Any]:
    mem_before = psutil.virtual_memory()
    psutil.cpu_percent(interval=None)
    t0 = perf_counter()
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": BENCH_PROMPT}],
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "temperature": 0.0,
                    "seed": 42,
                    "num_thread": num_thread,
                    "num_ctx": num_ctx,
                    "num_predict": min(num_predict, 96),
                },
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        wall_s = perf_counter() - t0
        cpu_pct = psutil.cpu_percent(interval=None)
        mem_after = psutil.virtual_memory()

        eval_count = int(data.get("eval_count") or 0)
        eval_dur_s = float(data.get("eval_duration") or 0) / 1e9
        load_dur_s = float(data.get("load_duration") or 0) / 1e9
        prompt_eval_s = float(data.get("prompt_eval_duration") or 0) / 1e9
        tps = round(eval_count / eval_dur_s, 2) if eval_dur_s > 0 else None

        return {
            "ok": True,
            "timeout": False,
            "wall_seconds": round(wall_s, 3),
            "load_duration_seconds": round(load_dur_s, 3),
            "prompt_eval_seconds": round(prompt_eval_s, 3),
            "eval_tokens": eval_count,
            "tokens_per_second": tps,
            "cpu_percent": round(cpu_pct, 1),
            "ram_used_percent_after": round(mem_after.percent, 1),
            "ram_delta_mb": round((mem_after.used - mem_before.used) / (1024 ** 2), 1),
        }
    except httpx.TimeoutException:
        return {"ok": False, "timeout": True, "wall_seconds": round(perf_counter() - t0, 3)}
    except Exception as exc:
        return {
            "ok": False,
            "timeout": False,
            "error_type": type(exc).__name__,
            "wall_seconds": round(perf_counter() - t0, 3),
        }


def run_benchmark(*, model: str = "llama3.1:8b", ollama_url: str = "http://127.0.0.1:11434", warmup_runs: int = 2, skip_inference: bool = False) -> dict[str, Any]:
    snapshot = detect_hardware(ollama_base_url=ollama_url, include_ollama=True)
    auto_perf = resolve_performance_config(snapshot, requested_profile="AUTO")

    profiles_to_test = ["ECO", "BALANCED"]
    if auto_perf.execution_mode != "CPU_ONLY":
        profiles_to_test.append("PERFORMANCE")

    profile_configs: dict[str, Any] = {}
    for p in ("ECO", "BALANCED", "PERFORMANCE"):
        profile_configs[p] = resolve_performance_config(snapshot, requested_profile=p).model_dump()

    benchmark_results: dict[str, Any] = {}
    if not skip_inference and snapshot.ollama.reachable:
        for prof in profiles_to_test:
            cfg = resolve_performance_config(snapshot, requested_profile=prof)
            cold = _run_single_ollama_call(
                base_url=ollama_url,
                model=model,
                num_thread=cfg.num_thread,
                num_ctx=cfg.num_ctx,
                num_predict=cfg.num_predict,
                keep_alive=cfg.keep_alive,
                timeout=cfg.llm_timeout_seconds,
            )
            warm_runs = [
                _run_single_ollama_call(
                    base_url=ollama_url,
                    model=model,
                    num_thread=cfg.num_thread,
                    num_ctx=cfg.num_ctx,
                    num_predict=cfg.num_predict,
                    keep_alive=cfg.keep_alive,
                    timeout=cfg.llm_timeout_seconds,
                )
                for _ in range(max(1, warmup_runs))
            ]
            all_runs = [cold, *warm_runs]
            ok_latencies = [r["wall_seconds"] for r in all_runs if r.get("ok")]
            warm_latencies = [r["wall_seconds"] for r in warm_runs if r.get("ok")]
            tps_vals = [r["tokens_per_second"] for r in all_runs if r.get("tokens_per_second") is not None]
            timeouts = sum(1 for r in all_runs if r.get("timeout"))
            errors = sum(1 for r in all_runs if not r.get("ok"))

            benchmark_results[prof] = {
                "options": {
                    "num_thread": cfg.num_thread,
                    "num_ctx": cfg.num_ctx,
                    "num_predict": cfg.num_predict,
                    "keep_alive": cfg.keep_alive,
                    "llm_timeout_seconds": cfg.llm_timeout_seconds,
                    "interview_http_timeout_seconds": cfg.interview_http_timeout_seconds,
                    "agent_interview_timeout_seconds": cfg.agent_interview_timeout_seconds,
                    "proxy_timeout_seconds": cfg.proxy_timeout_seconds,
                },
                "cold_run": cold,
                "warm_runs": warm_runs,
                "summary": {
                    "total_runs": len(all_runs),
                    "success_rate": round((len(all_runs) - errors) / len(all_runs), 4),
                    "timeout_count": timeouts,
                    "error_count": errors,
                    "p50_latency_seconds": _percentile(ok_latencies, 50),
                    "p95_latency_seconds": _percentile(ok_latencies, 95),
                    "warm_p50_latency_seconds": _percentile(warm_latencies, 50),
                    "mean_tokens_per_second": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None,
                    "cold_load_seconds": cold.get("load_duration_seconds"),
                    "cold_prompt_eval_seconds": cold.get("prompt_eval_seconds"),
                },
            }

    # Log real measured metrics to MLflow (never log fake error_rate=0 when skipped!)
    tracker = get_tracking_manager()
    mlflow_status: dict[str, Any] = {"tracked": False, "reason": "skipped_no_inference"}
    if benchmark_results:
        best_prof = auto_perf.effective_profile if auto_perf.effective_profile in benchmark_results else profiles_to_test[0]
        s = benchmark_results[best_prof]["summary"]
        metrics: dict[str, float] = {
            "cpu_utilization_percent": float(snapshot.cpu.utilization_percent),
            "ram_used_percent": float(snapshot.memory.used_percent),
            "ram_available_gb": float(snapshot.memory.available_gb),
            "timeout_count": float(s["timeout_count"]),
            "task_success_rate": float(s["success_rate"]),
            "error_rate": float(s["error_count"] / max(1, s["total_runs"])),
            "cpu_fallback_count": 1.0 if auto_perf.fallback_reason else 0.0,
        }
        if s.get("p50_latency_seconds") is not None:
            metrics["p50_latency_seconds"] = float(s["p50_latency_seconds"])
        if s.get("p95_latency_seconds") is not None:
            metrics["p95_latency_seconds"] = float(s["p95_latency_seconds"])
        if s.get("mean_tokens_per_second") is not None:
            metrics["tokens_per_second"] = float(s["mean_tokens_per_second"])
        if s.get("cold_load_seconds") is not None:
            metrics["model_load_seconds"] = float(s["cold_load_seconds"])
        if s.get("cold_prompt_eval_seconds") is not None:
            metrics["ttft_seconds"] = float(s["cold_prompt_eval_seconds"])

        mlflow_status = tracker.log_module_experiment(
            module="hardware_performance",
            model_name=model,
            model_version=f"{auto_perf.execution_mode}-{best_prof}",
            metrics=metrics,
            hyperparameters={
                "requested_profile": auto_perf.requested_profile,
                "effective_profile": auto_perf.effective_profile,
                "execution_mode": auto_perf.execution_mode,
                "profiles_tested": ",".join(profiles_to_test),
                "cpu_logical_cores": snapshot.cpu.logical_cores,
                "ram_total_gb": snapshot.memory.total_gb,
                "ollama_remote": snapshot.ollama.is_remote,
                "num_thread": auto_perf.num_thread,
                "num_ctx": auto_perf.num_ctx,
                "keep_alive": auto_perf.keep_alive,
            },
            run_name=f"hw-{auto_perf.execution_mode.lower()}-{best_prof.lower()}",
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "ollama_url": ollama_url,
        "hardware": snapshot.model_dump(),
        "auto_profile": auto_perf.model_dump(),
        "profiles_resolved": profile_configs,
        "inference_executed": bool(benchmark_results),
        "profiles_benchmarked": benchmark_results,
        "mlflow": mlflow_status,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TalentFlow AI hardware-aware benchmark")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(
        model=args.model,
        ollama_url=args.ollama_url,
        warmup_runs=args.warmup_runs,
        skip_inference=args.skip_inference,
    )
    print(f"EXECUTION_MODE={report['auto_profile']['execution_mode']} EFFECTIVE_PROFILE={report['auto_profile']['effective_profile']}")
    print(f"INFERENCE_EXECUTED={report['inference_executed']} MLFLOW_RUN_ID={report['mlflow'].get('run_id')}")
    for prof, data in report["profiles_benchmarked"].items():
        s = data["summary"]
        print(
            f"  [{prof}] success={s['success_rate']} P50={s['p50_latency_seconds']}s "
            f"P95={s['p95_latency_seconds']}s warm_P50={s['warm_p50_latency_seconds']}s "
            f"tps={s['mean_tokens_per_second']} load={s['cold_load_seconds']}s"
        )


if __name__ == "__main__":
    main()
