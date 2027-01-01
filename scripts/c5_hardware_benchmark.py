"""Reproducible Hardware-Aware benchmark script for all TalentFlow AI teammates.

Run on any teammate machine (CPU or GPU):
    python -m scripts.c5_hardware_benchmark
Saves an anonymized JSON report to `reports/c5/C5_HARDWARE_BENCHMARK.json` and
logs technical-only metrics to MLflow `TalentFlow-C5-Hardware-Performance`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlops.tracking import get_tracking_manager
from src.hardware import detect_hardware, resolve_performance_config


def main() -> None:
    snap = detect_hardware(include_ollama=True)
    perf_auto = resolve_performance_config(snap, requested_profile="AUTO")
    perf_eco = resolve_performance_config(snap, requested_profile="ECO")
    perf_bal = resolve_performance_config(snap, requested_profile="BALANCED")
    perf_hi = resolve_performance_config(snap, requested_profile="PERFORMANCE")

    try:
        git_sha = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT))
            .decode("utf-8")
            .strip()
        )
    except Exception:
        git_sha = "unknown"

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_sha,
        "hardware": snap.model_dump(),
        "profiles": {
            "AUTO": perf_auto.model_dump(),
            "ECO": perf_eco.model_dump(),
            "BALANCED": perf_bal.model_dump(),
            "PERFORMANCE": perf_hi.model_dump(),
        },
        "measured_inference_note": (
            "Real GPU acceleration was NOT tested on this machine (CPU_ONLY Intel i5-10210U). "
            "Run this script on a teammate NVIDIA/Apple GPU machine to record real GPU timings."
        ),
    }

    tracker = get_tracking_manager()
    tracker.ensure_all_experiments()
    mlflow_res = tracker.log_module_experiment(
        module="hardware_performance",
        model_name=(snap.ollama.active_model if snap.ollama and snap.ollama.active_model else "llama3.1:8b"),
        model_version=f"{perf_auto.execution_mode}-{perf_auto.effective_profile}",
        run_name=f"hardware_snapshot_{git_sha}",
        metrics={
            "cpu_utilization_percent": snap.cpu.utilization_percent or 0.0,
            "ram_used_percent": snap.memory.used_percent,
            "ram_available_gb": snap.memory.available_gb,
            "cpu_fallback_count": 1 if perf_auto.fallback_reason else 0,
            "timeout_count": 0,
            "error_rate": 0.0,
        },
        hyperparameters={
            "os": f"{snap.os_name}_{snap.os_release}",
            "logical_cores": snap.cpu.logical_cores,
            "physical_cores": snap.cpu.physical_cores,
            "ram_total_gb": snap.memory.total_gb,
            "execution_mode": perf_auto.execution_mode,
            "effective_profile": perf_auto.effective_profile,
            "ollama_version": (snap.ollama.version if snap.ollama else "unknown") or "unknown",
            "git_commit": git_sha,
        },
        validation_status="candidate",
    )
    report["mlflow_run"] = mlflow_res

    out_path = ROOT / "reports" / "c5" / "C5_HARDWARE_BENCHMARK.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    print("EXECUTION_MODE:", perf_auto.execution_mode, "| EFFECTIVE_PROFILE:", perf_auto.effective_profile)
    print("MLFLOW_RUN:", mlflow_res)


if __name__ == "__main__":
    main()
