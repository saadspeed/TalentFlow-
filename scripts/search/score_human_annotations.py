"""Calcule les métriques définitives (Recall@5 relatif au pool, Precision@K, MRR, NDCG@10)
à partir du fichier d'annotations humaines complété, et génère tableaux + graphiques.

Ne génère JAMAIS d'annotations automatiques.

Usage depuis la racine du projet :
    python -m scripts.search.score_human_annotations --annotations reports/search/annotations_human.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.search.config import DEFAULT_CONFIG
from src.search.evaluation import evaluate_ranked_results
from src.search.search_service import get_search_service


def load_human_annotations(csv_path: Path) -> tuple[dict[str, str], dict[str, dict[str, float]], int, int]:
    """Charge et valide les annotations humaines sans jamais inventer de labels."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier d'annotations introuvable : {csv_path}")

    queries_by_id: dict[str, str] = {}
    relevance_by_qid: dict[str, dict[str, float]] = defaultdict(dict)
    total_rows = 0
    labeled_rows = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"query_id", "query", "candidate_id", "relevance", "annotation_source"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes requises manquantes dans {csv_path} : {sorted(missing)}")

        for row in reader:
            total_rows += 1
            qid = (row.get("query_id") or "").strip()
            query = (row.get("query") or "").strip()
            cid = (row.get("candidate_id") or "").strip()
            raw_rel = (row.get("relevance") or "").strip()
            source = (row.get("annotation_source") or "").strip()
            if not qid or not query or not cid:
                continue
            queries_by_id[qid] = query

            if raw_rel == "" or source == "pending_human_annotation":
                continue

            val = float(raw_rel)
            if val not in (0.0, 1.0, 2.0):
                raise ValueError(
                    f"Valeur de pertinence invalide ({raw_rel}) pour ({qid}, {cid}). "
                    "Valeurs attendues : 0 (non pertinent), 1 (pertinent), 2 (très pertinent)."
                )
            relevance_by_qid[qid][cid] = val
            labeled_rows += 1

    return queries_by_id, dict(relevance_by_qid), total_rows, labeled_rows


def _generate_charts(results: list[dict[str, Any]], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    if not results:
        return generated

    labels = [r["method"] for r in results]
    x = np.arange(len(labels))
    w = 0.2

    r5 = [r["recall_at_5"] for r in results]
    p5 = [r["precision_at_5"] for r in results]
    mrr = [r["mrr"] for r in results]
    ndcg = [r["ndcg_at_10"] for r in results]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * w, r5, w, label="Recall@5 (pool)", color="#2563eb")
    ax.bar(x - 0.5 * w, p5, w, label="Precision@5", color="#0ea5e9")
    ax.bar(x + 0.5 * w, mrr, w, label="MRR", color="#10b981")
    ax.bar(x + 1.5 * w, ndcg, w, label="NDCG@10", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Évaluation humaine — Comparaison BM25 vs E5+FAISS vs Hybride")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p1 = out_dir / "human_methods_comparison.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    # Latences moyennes et P95
    lat_mean = [r["latency"]["mean_ms"] for r in results]
    lat_p95 = [r["latency"]["p95_ms"] for r in results]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - 0.18, lat_mean, 0.35, label="Moyenne (ms)", color="#6366f1")
    ax.bar(x + 0.18, lat_p95, 0.35, label="P95 (ms)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Latence (ms)")
    ax.set_title("Latence par requête — Évaluation humaine")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p2 = out_dir / "human_latency_comparison.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    return generated


def _write_markdown_report(payload: dict[str, Any], out_path: Path) -> Path:
    lines = [
        "# Rapport d'évaluation humaine — Module 2 (TalentFlow AI)",
        "",
        f"- **Fichier source :** `{payload['annotations_file']}`",
        f"- **Paires annotées :** `{payload['labeled_rows']} / {payload['total_rows']}`",
        f"- **Requêtes évaluées (≥ 1 pertinent) :** `{payload['queries_evaluated']}`",
        f"- **Taux de couverture moyen des candidats Top-5 par les annotations :**",
    ]
    for eng, cov in payload.get("mean_top5_annotated_coverage", {}).items():
        lines.append(f"  - `{eng}` : `{cov}` / 5")
    lines.extend(
        [
            "",
            "> **Limite méthodologique importante (Recall@5) :** les annotations couvrant un pool limité de candidats par requête (et non les 2 647 CV exhaustivement), le `Recall@5` affiché ci-dessous est un **Recall@5 relatif au pool annoté** (et les candidats non annotés sont comptés comme non pertinents dans `Precision@5`).",
            "",
            "## Tableau comparatif",
            "",
            "| Méthode | Recall@5 (pool) | Recall@10 (pool) | Precision@5 | Precision@10 | MRR | NDCG@10 | Latence moy (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in payload["results"]:
        lines.append(
            f"| **{r['method']}** | {r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | "
            f"{r['precision_at_5']:.4f} | {r['precision_at_10']:.4f} | {r['mrr']:.4f} | "
            f"{r['ndcg_at_10']:.4f} | {r['latency']['mean_ms']:.2f} |"
        )
    if payload.get("plots"):
        lines.extend(["", "## Graphiques générés", ""])
        for p in payload["plots"]:
            lines.append(f"- `{p}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def compute_human_evaluation(
    annotations_path: Path,
    *,
    alpha: float = 0.85,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    queries_by_id, rel_by_qid, total_rows, labeled_rows = load_human_annotations(annotations_path)
    if labeled_rows == 0:
        return {
            "status": "no_annotations",
            "total_rows": total_rows,
            "labeled_rows": 0,
            "message": "Aucune annotation humaine saisie pour le moment.",
        }

    annotated_qids = [qid for qid, rel_map in rel_by_qid.items() if any(v > 0 for v in rel_map.values())]
    if not annotated_qids:
        return {
            "status": "no_positive_annotations",
            "total_rows": total_rows,
            "labeled_rows": labeled_rows,
            "message": "Aucune requête annotée ne contient de candidat pertinent (relevance > 0).",
        }

    service = get_search_service()
    service.embedding_engine.local_files_only = True

    modes: list[tuple[str, str, str, float]] = [
        ("BM25Okapi", "bm25", "weighted", 0.0),
    ]
    if service.faiss_ready:
        modes.extend(
            [
                ("E5 + FAISS", "semantic", "weighted", 1.0),
                (f"Hybride pondéré (α={alpha})", "hybrid", "weighted", alpha),
                (f"Hybride RRF (α={alpha})", "hybrid", "rrf", alpha),
            ]
        )

    results: list[dict[str, Any]] = []
    coverage_accum: dict[str, list[int]] = defaultdict(list)

    for label, mode, fusion_method, a in modes:
        ranked_lists = []
        rel_lists = []
        latencies = []
        for qid in annotated_qids:
            resp = service.search_detailed(
                queries_by_id[qid],
                top_k=10,
                mode=mode,  # type: ignore[arg-type]
                fusion_method=fusion_method,  # type: ignore[arg-type]
                alpha=a,
            )
            ranked = [r.candidate_id for r in resp.results]
            ranked_lists.append(ranked)
            rel_lists.append(rel_by_qid[qid])
            latencies.append(resp.latency_ms)
            annotated_set = set(rel_by_qid[qid].keys())
            coverage_accum[label].append(len(set(ranked[:5]) & annotated_set))

        summary = evaluate_ranked_results(
            ranked_lists,
            rel_lists,
            method=label,
            split="human_annotated_pooled",
            evaluation_type="human_annotated_pooled",
            latencies_ms=latencies,
        )
        results.append(summary.to_dict())

    out_dir = (output_json or (DEFAULT_CONFIG.reports_dir / "human_evaluation_summary.json")).parent
    plots = _generate_charts(results, out_dir)

    payload = {
        "status": "ok",
        "annotations_file": str(annotations_path),
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "queries_evaluated": len(annotated_qids),
        "recall_definition": "pooled_recall_at_k",
        "recall_limitation": (
            "Le Recall@5 est calculé relativement au pool de candidats annotés humainement "
            "(5 candidats par requête), et non sur l'ensemble exhaustif des 2 647 CV."
        ),
        "mean_top5_annotated_coverage": {
            label: round(float(np.mean(vals)), 2) for label, vals in coverage_accum.items()
        },
        "results": results,
        "plots": plots,
    }

    json_path = output_json or (out_dir / "human_evaluation_summary.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = output_md or (out_dir / "human_evaluation_report.md")
    _write_markdown_report(payload, md_path)
    payload["report_md"] = str(md_path)
    payload["summary_json"] = str(json_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculer les métriques IR sur annotations humaines.")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "annotations_human.csv",
    )
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--output", type=Path, default=DEFAULT_CONFIG.reports_dir / "human_evaluation_summary.json")
    args = parser.parse_args()

    payload = compute_human_evaluation(args.annotations, alpha=args.alpha, output_json=args.output)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
