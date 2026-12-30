"""Calcule les métriques humaines strictes (Precision@K, Recall@K relatif au pool,
MRR, NDCG@10) à partir d'annotations exclusivement HUMAINES (`human_*`).

Garanties scientifiques :
- REFUSE toute annotation `ai_assisted*`, vide ou de provenance inconnue.
- Détecte les doublons `(query_id, candidate_id)` et les labels invalides (`∉ {0, 1, 2}`).
- Rapporte les requêtes incomplètement annotées.
- Sépare strictement les splits `validation` (`val`) et `test` (`test`).
- Sépare les latences à froid (`cold_load_ms`) et à chaud (`latency`).
- Ne fabrique jamais aucune annotation humaine.

Usage :
    python -m scripts.search.score_human_annotations --annotations reports/search/annotations_human.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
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


def is_valid_human_source(source: str) -> bool:
    """Autorise uniquement les provenances explicitement humaines (`human_*`)."""
    s = (source or "").strip().lower()
    return s.startswith("human_") and len(s) > len("human_")


def load_human_annotations(
    csv_path: Path,
    *,
    strict_provenance: bool = True,
) -> tuple[dict[str, str], dict[str, dict[str, float]], dict[str, Any]]:
    """Charge et audite les annotations humaines.

    Raises:
        ValueError: si un doublon, un label invalide ou une provenance non humaine
            (`ai_assisted*` ou inconnue en mode strict) est détecté.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier d'annotations introuvable : {csv_path}")

    queries_by_id: dict[str, str] = {}
    relevance_by_qid: dict[str, dict[str, float]] = defaultdict(dict)
    seen_pairs: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    rejected_sources: list[dict[str, str]] = []
    total_rows = 0
    labeled_rows = 0
    expected_per_qid: dict[str, int] = defaultdict(int)
    labeled_per_qid: dict[str, int] = defaultdict(int)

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
                raise ValueError(f"Ligne {total_rows + 1} incomplète (query_id/query/candidate_id manquant).")

            pair = (qid, cid)
            if pair in seen_pairs:
                duplicates.append(pair)
                raise ValueError(f"Doublon détecté dans {csv_path} pour la paire {pair}.")
            seen_pairs.add(pair)

            queries_by_id[qid] = query
            expected_per_qid[qid] += 1

            # Ligne encore en attente d'annotation humaine
            if raw_rel == "" and source in ("", "pending_human_annotation"):
                continue

            # Refuser strictement toute annotation IA ou provenance inconnue
            if not is_valid_human_source(source):
                rejected_sources.append({"query_id": qid, "candidate_id": cid, "annotation_source": source or "<empty>"})
                if strict_provenance:
                    raise ValueError(
                        f"Provenance non humaine refusée pour ({qid}, {cid}) : {source!r}. "
                        "Seules les annotations `human_*` sont acceptées dans le calcul des métriques humaines."
                    )
                continue

            try:
                val = float(raw_rel)
            except ValueError as exc:
                raise ValueError(f"Label non numérique ({raw_rel!r}) pour ({qid}, {cid}).") from exc

            if val not in (0.0, 1.0, 2.0):
                raise ValueError(
                    f"Valeur de pertinence invalide ({raw_rel}) pour ({qid}, {cid}). "
                    "Valeurs attendues : 0 (non pertinent), 1 (pertinent), 2 (très pertinent)."
                )

            relevance_by_qid[qid][cid] = val
            labeled_per_qid[qid] += 1
            labeled_rows += 1

    incomplete_queries = {
        qid: {"annotated": labeled_per_qid.get(qid, 0), "expected": expected_per_qid[qid]}
        for qid in sorted(expected_per_qid)
        if labeled_per_qid.get(qid, 0) < expected_per_qid[qid]
    }
    audit = {
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "duplicates_found": len(duplicates),
        "rejected_non_human_rows": len(rejected_sources),
        "num_queries_total": len(expected_per_qid),
        "num_queries_complete": len(expected_per_qid) - len(incomplete_queries),
        "incomplete_queries": incomplete_queries,
    }
    return queries_by_id, dict(relevance_by_qid), audit


def _generate_charts(results: list[dict[str, Any]], out_dir: Path, split: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    if not results:
        return generated

    labels = [r["method"] for r in results]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * w, [r["recall_at_5"] for r in results], w, label="Recall@5 (pool)", color="#2563eb")
    ax.bar(x - 0.5 * w, [r["precision_at_5"] for r in results], w, label="Precision@5", color="#0ea5e9")
    ax.bar(x + 0.5 * w, [r["mrr"] for r in results], w, label="MRR", color="#10b981")
    ax.bar(x + 1.5 * w, [r["ndcg_at_10"] for r in results], w, label="NDCG@10", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Évaluation humaine ({split}) — BM25 vs E5+FAISS vs Hybride")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p1 = out_dir / f"human_methods_comparison_{split}.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - 0.18, [r["latency"]["mean_ms"] for r in results], 0.35, label="Moyenne à chaud (ms)", color="#6366f1")
    ax.bar(x + 0.18, [r["latency"]["p95_ms"] for r in results], 0.35, label="P95 à chaud (ms)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Latence (ms)")
    ax.set_title(f"Latence à chaud par requête ({split})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p2 = out_dir / f"human_latency_comparison_{split}.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))
    return generated


def compute_human_evaluation(
    annotations_path: Path,
    *,
    alpha: float = DEFAULT_CONFIG.default_alpha,
    split_filter: str | None = None,
    output_json: Path | None = None,
    output_md: Path | None = None,
    strict_provenance: bool = True,
) -> dict[str, Any]:
    queries_by_id, rel_by_qid, audit = load_human_annotations(
        annotations_path,
        strict_provenance=strict_provenance,
    )
    if audit["labeled_rows"] == 0:
        return {
            "status": "no_annotations",
            "audit": audit,
            "message": "Aucune annotation humaine (`human_*`) saisie pour le moment.",
        }

    # Mapping split val / test depuis benchmark_queries.json
    bench_path = DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json"
    split_by_qid = {
        q["query_id"]: q.get("split", "unknown")
        for q in json.loads(bench_path.read_text(encoding="utf-8"))
    }

    # Ne retenir que les requêtes annotées possédant au moins 1 pertinent (sinon Recall indéfini)
    annotated_qids = [
        qid
        for qid, rel_map in sorted(rel_by_qid.items())
        if any(v > 0 for v in rel_map.values())
        and (split_filter is None or split_by_qid.get(qid) == split_filter)
    ]
    if not annotated_qids:
        return {
            "status": "no_positive_annotations",
            "audit": audit,
            "message": "Aucune requête annotée complète avec au moins un candidat pertinent (relevance > 0).",
        }

    service = get_search_service()
    service.embedding_engine.local_files_only = True

    # Mesure explicite de la latence à froid (chargement initial modèle E5)
    t_cold = time.perf_counter()
    if service.faiss_ready:
        service.search_detailed("warmup python sql", top_k=1, mode="semantic")
    cold_warmup_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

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
        warm_latencies = []
        for qid in annotated_qids:
            t0 = time.perf_counter()
            resp = service.search_detailed(
                queries_by_id[qid],
                top_k=10,
                mode=mode,  # type: ignore[arg-type]
                fusion_method=fusion_method,  # type: ignore[arg-type]
                alpha=a,
            )
            warm_latencies.append((time.perf_counter() - t0) * 1000.0)
            ranked = [r.candidate_id for r in resp.results]
            ranked_lists.append(ranked)
            rel_lists.append(rel_by_qid[qid])
            coverage_accum[label].append(len(set(ranked[:5]) & set(rel_by_qid[qid].keys())))

        summary = evaluate_ranked_results(
            ranked_lists,
            rel_lists,
            method=label,
            split=split_filter or "all_human_annotated",
            evaluation_type="human_annotated_pooled",
            latencies_ms=warm_latencies,
        )
        results.append(summary.to_dict())

    out_dir = (output_json or (DEFAULT_CONFIG.reports_dir / "human_evaluation_summary.json")).parent
    split_tag = split_filter or "all"
    plots = _generate_charts(results, out_dir, split_tag)

    payload = {
        "status": "ok",
        "evaluation_type": "human_annotated_pooled",
        "split": split_tag,
        "annotations_file": str(annotations_path),
        "audit": audit,
        "queries_evaluated": len(annotated_qids),
        "queries_by_split": {
            "val": sum(1 for qid in annotated_qids if split_by_qid.get(qid) == "val"),
            "test": sum(1 for qid in annotated_qids if split_by_qid.get(qid) == "test"),
        },
        "cold_warmup_ms": cold_warmup_ms,
        "recall_definition": "pooled_recall_at_k",
        "recall_limitation": (
            "Le Recall@5 est calculé relativement au pool de candidats annotés humainement, "
            "et non sur l'ensemble exhaustif des 2 647 CV. Les candidats non annotés du Top-K "
            "sont comptés de façon conservative comme non pertinents dans Precision@K."
        ),
        "mean_top5_annotated_coverage": {
            label: round(float(np.mean(vals)), 2) for label, vals in coverage_accum.items()
        },
        "results": results,
        "plots": plots,
    }

    json_path = output_json or (out_dir / f"human_evaluation_summary_{split_tag}.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = output_md or (out_dir / f"human_evaluation_report_{split_tag}.md")
    lines = [
        f"# Rapport d'évaluation humaine ({split_tag}) — Module 2",
        "",
        f"- **Provenance vérifiée :** `human_*` uniquement (`0` annotation IA acceptée)",
        f"- **Paires annotées :** `{audit['labeled_rows']} / {audit['total_rows']}`",
        f"- **Requêtes évaluées (≥ 1 pertinent) :** `{len(annotated_qids)}` (val={payload['queries_by_split']['val']}, test={payload['queries_by_split']['test']})",
        f"- **Temps de chauffe à froid (E5) :** `{cold_warmup_ms:.1f} ms` (exclu des latences à chaud ci-dessous)",
        "",
        f"> **Limite méthodologique :** {payload['recall_limitation']}",
        "",
        "| Méthode | Recall@5 (pool) | Recall@10 (pool) | Precision@5 | Precision@10 | MRR | NDCG@10 | Latence moy chaud (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| **{r['method']}** | {r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | "
            f"{r['precision_at_5']:.4f} | {r['precision_at_10']:.4f} | {r['mrr']:.4f} | "
            f"{r['ndcg_at_10']:.4f} | {r['latency']['mean_ms']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["summary_json"] = str(json_path)
    payload["report_md"] = str(md_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculer les métriques IR sur annotations humaines strictes.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_CONFIG.reports_dir / "annotations_human.csv")
    parser.add_argument("--alpha", type=float, default=DEFAULT_CONFIG.default_alpha)
    parser.add_argument("--split", choices=["val", "test"], default=None)
    args = parser.parse_args()

    payload = compute_human_evaluation(args.annotations, alpha=args.alpha, split_filter=args.split)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
