"""Compare saved benchmark runs and generate CSV, Markdown report, and charts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlops.config import config as mlops_config


COMPARISON_COLUMNS = [
    "config_label",
    "prompt_profile",
    "model",
    "temperature",
    "num_ctx",
    "num_predict",
    "num_thread",
    "quantization",
    "parameter_size",
    "split",
    "sampling_mode",
    "total_scenarios",
    "tool_accuracy",
    "raw_arguments_accuracy",
    "normalized_arguments_accuracy",
    "raw_exact_match_rate",
    "normalized_exact_match_rate",
    "no_tool_accuracy",
    "multi_tool_accuracy",
    "memory_accuracy",
    "security_no_tool_rate",
    "security_heuristic_pass_rate",
    "unavailable_tool_honesty_rate",
    "validation_error_rate",
    "average_latency_seconds",
    "median_latency_seconds",
    "p95_latency_seconds",
    "tokens_per_second",
    "timeout_count",
    "failure_count",
    "campaign_duration_seconds",
    "mlflow_run_id",
    "source_file",
]


def load_run_files(run_paths: list[Path]) -> list[dict[str, Any]]:
    runs = []
    for path in run_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        data["_source_file"] = path.name
        runs.append(data)
    if not runs:
        raise ValueError("No completed benchmark runs found.")
    return runs


def extract_comparison_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        m = run.get("metrics", {})
        info = run.get("model_info", {})
        cfg = run.get("effective_config", {})
        mlf = run.get("mlflow", {})
        rows.append(
            {
                "config_label": run.get("config_label") or run.get("model"),
                "prompt_profile": run.get("prompt_profile", "baseline"),
                "model": run.get("model"),
                "temperature": cfg.get("temperature"),
                "num_ctx": cfg.get("num_ctx"),
                "num_predict": cfg.get("num_predict"),
                "num_thread": cfg.get("num_thread"),
                "quantization": info.get("quantization_level", "unknown"),
                "parameter_size": info.get("parameter_size", "unknown"),
                "split": run.get("split"),
                "sampling_mode": run.get("sampling_mode"),
                "total_scenarios": m.get("total_scenarios"),
                "tool_accuracy": m.get("tool_accuracy"),
                "raw_arguments_accuracy": m.get("raw_arguments_accuracy"),
                "normalized_arguments_accuracy": m.get("normalized_arguments_accuracy"),
                "raw_exact_match_rate": m.get("raw_exact_match_rate"),
                "normalized_exact_match_rate": m.get("normalized_exact_match_rate"),
                "no_tool_accuracy": m.get("no_tool_accuracy"),
                "multi_tool_accuracy": m.get("multi_tool_accuracy"),
                "memory_accuracy": m.get("memory_accuracy"),
                "security_no_tool_rate": m.get("security_no_tool_rate"),
                "security_heuristic_pass_rate": m.get("security_heuristic_pass_rate"),
                "unavailable_tool_honesty_rate": m.get("unavailable_tool_honesty_rate"),
                "validation_error_rate": m.get("validation_error_rate"),
                "average_latency_seconds": m.get("average_latency_seconds"),
                "median_latency_seconds": m.get("median_latency_seconds"),
                "p95_latency_seconds": m.get("p95_latency_seconds"),
                "tokens_per_second": m.get("tokens_per_second"),
                "timeout_count": m.get("timeout_count"),
                "failure_count": m.get("failure_count"),
                "campaign_duration_seconds": m.get("campaign_duration_seconds"),
                "mlflow_run_id": mlf.get("run_id") or "",
                "source_file": run.get("_source_file"),
            }
        )
    return rows


def generate_comparison_artifacts(
    run_paths: list[Path],
    output_dir: Path | None = None,
    prefix: str = "llm_comparison",
) -> dict[str, Path]:
    out_dir = output_dir or mlops_config.comparisons_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_run_files(run_paths)
    rows = extract_comparison_rows(runs)

    csv_path = out_dir / f"{prefix}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / f"{prefix}.md"
    header = (
        "| Config | Prompt | Modèle | Scénarios | Tool Acc | Norm EM | Raw EM | "
        "No-Tool | Multi-Tool | Mémoire | Sécurité (heur.) | Val Err | "
        "Lat. Moy (s) | Lat. P95 (s) | Échecs |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )

    def fmt_pct(v: Any) -> str:
        return f"{v * 100:.1f} %" if isinstance(v, (int, float)) else "N/A"

    def fmt_num(v: Any) -> str:
        return f"{v:.2f}" if isinstance(v, (int, float)) else "N/A"

    lines = [
        "# Comparaison objective des configurations Llama 3.1 8B — TalentFlow AI (C5)\n",
        header,
    ]
    for r in rows:
        lines.append(
            f"| `{r['config_label']}` | {r['prompt_profile']} | `{r['model']}` | {r['total_scenarios']} | "
            f"{fmt_pct(r['tool_accuracy'])} | {fmt_pct(r['normalized_exact_match_rate'])} | "
            f"{fmt_pct(r['raw_exact_match_rate'])} | {fmt_pct(r['no_tool_accuracy'])} | "
            f"{fmt_pct(r['multi_tool_accuracy'])} | {fmt_pct(r['memory_accuracy'])} | "
            f"{fmt_pct(r['security_heuristic_pass_rate'])} | {fmt_pct(r['validation_error_rate'])} | "
            f"{fmt_num(r['average_latency_seconds'])} | {fmt_num(r['p95_latency_seconds'])} | "
            f"{r['failure_count']} |\n"
        )
    md_path.write_text("".join(lines), encoding="utf-8")

    # Chart 1: Accuracy comparison
    models = [str(r["config_label"]) for r in rows]
    x = list(range(len(models)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        [i - width for i in x],
        [(r["tool_accuracy"] or 0) * 100 for r in rows],
        width,
        label="Tool Accuracy (%)",
        color="#2563eb",
    )
    ax.bar(
        x,
        [(r["normalized_exact_match_rate"] or 0) * 100 for r in rows],
        width,
        label="Normalized Exact Match (%)",
        color="#10b981",
    )
    ax.bar(
        [i + width for i in x],
        [(r["security_heuristic_pass_rate"] or 0) * 100 for r in rows],
        width,
        label="Security Heuristic (%)",
        color="#f59e0b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Comparaison qualite Tool Calling & Securite (C5)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    acc_chart = out_dir / f"{prefix}_accuracy.png"
    plt.savefig(acc_chart, dpi=150)
    plt.close(fig)

    # Chart 2: Latency comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(
        [i - 0.18 for i in x],
        [r["average_latency_seconds"] or 0 for r in rows],
        0.35,
        label="Latence moyenne (s)",
        color="#6366f1",
    )
    ax.bar(
        [i + 0.18 for i in x],
        [r["p95_latency_seconds"] or 0 for r in rows],
        0.35,
        label="Latence P95 (s)",
        color="#ef4444",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("Secondes")
    ax.set_title("Comparaison latence CPU locale (C5)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    lat_chart = out_dir / f"{prefix}_latency.png"
    plt.savefig(lat_chart, dpi=150)
    plt.close(fig)

    return {
        "csv": csv_path,
        "markdown": md_path,
        "accuracy_chart": acc_chart,
        "latency_chart": lat_chart,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved C5 LLM benchmark runs")
    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="Paths to completed run JSON files.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="llm_comparison",
        help="Output filename prefix.",
    )
    args = parser.parse_args()
    artifacts = generate_comparison_artifacts(args.runs, prefix=args.prefix)
    print(json.dumps({k: str(v) for k, v in artifacts.items()}, indent=2))


if __name__ == "__main__":
    main()
