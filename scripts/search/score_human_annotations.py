"""Calcule les métriques définitives (Recall@5, Precision@K, MRR, NDCG@10)
à partir du fichier d'annotations humaines complété.

Ne génère JAMAIS d'annotations automatiques.

Usage depuis la racine du projet :
    python -m scripts.search.score_human_annotations --annotations reports/search/annotations_template.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculer les métriques IR sur annotations humaines.")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "annotations_template.csv",
    )
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--output", type=Path, default=DEFAULT_CONFIG.reports_dir / "human_evaluation_summary.json")
    args = parser.parse_args()

    queries_by_id, rel_by_qid, total_rows, labeled_rows = load_human_annotations(args.annotations)
    print(f"Lignes totales : {total_rows} | Lignes annotées humainement : {labeled_rows}")

    if labeled_rows == 0:
        print(
            "Aucune annotation humaine saisie pour le moment. "
            "Complétez la colonne `relevance` (0, 1 ou 2) et `annotation_source` (ex: `human_bilal`) "
            "dans le fichier CSV avant de relancer ce script."
        )
        return

    annotated_qids = [qid for qid, rel_map in rel_by_qid.items() if any(v > 0 for v in rel_map.values())]
    if not annotated_qids:
        print("Aucune requête annotée ne contient de candidat pertinent (relevance > 0).")
        return

    service = get_search_service()
    service.embedding_engine.local_files_only = True

    modes: list[tuple[str, str, str, float]] = [
        ("BM25Okapi", "bm25", "weighted", 0.0),
    ]
    if service.faiss_ready:
        modes.extend(
            [
                ("E5 + FAISS", "semantic", "weighted", 1.0),
                (f"Hybride pondéré (α={args.alpha})", "hybrid", "weighted", args.alpha),
                (f"Hybride RRF (α={args.alpha})", "hybrid", "rrf", args.alpha),
            ]
        )

    results: list[dict[str, Any]] = []
    for label, mode, fusion_method, alpha in modes:
        ranked_lists = []
        rel_lists = []
        latencies = []
        for qid in annotated_qids:
            resp = service.search_detailed(
                queries_by_id[qid],
                top_k=10,
                mode=mode,  # type: ignore[arg-type]
                fusion_method=fusion_method,  # type: ignore[arg-type]
                alpha=alpha,
            )
            ranked_lists.append([r.candidate_id for r in resp.results])
            rel_lists.append(rel_by_qid[qid])
            latencies.append(resp.latency_ms)

        summary = evaluate_ranked_results(
            ranked_lists,
            rel_lists,
            method=label,
            split="human_annotated",
            evaluation_type="human_annotated",
            latencies_ms=latencies,
        )
        results.append(summary.to_dict())

    payload = {
        "annotations_file": str(args.annotations),
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "queries_evaluated": len(annotated_qids),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
