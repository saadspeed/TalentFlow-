"""Construit un jeu équitable et en aveugle de 150 paires (30 requêtes × 5 candidats).

Principe de pooling équilibré (sans biais envers un seul moteur) :
- Pour chaque requête Q01..Q30, récupère le Top 5 de :
  1. BM25Okapi
  2. E5 + FAISS
  3. Hybride pondéré (alpha=0.85)
- Sélectionne 5 candidats uniques par tourniquet (round-robin) en faisant
  pivoter le moteur de départ selon l'index de la requête.
- Mélange de façon déterministe l'ordre de présentation des 5 candidats
  afin que l'annotateur humain ignore le moteur source et le rang d'origine.
- Ne remplit JAMAIS aucune annotation (colonne `relevance` strictement vide).

Les statistiques de couverture du pool sont enregistrées séparément dans
`reports/search/annotation_pool_stats.json` (sans exposer la source pendant l'annotation).

Usage depuis la racine du projet :
    python -m scripts.search.build_annotation_pool
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.search.config import DEFAULT_CONFIG
from src.search.search_service import get_search_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_fair_pool(
    *,
    queries_path: Path | None = None,
    output_csv: Path | None = None,
    stats_json: Path | None = None,
    candidates_per_query: int = 5,
    pool_mode: str = "round_robin",
    alpha: float = DEFAULT_CONFIG.default_alpha,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    out_csv = output_csv or (DEFAULT_CONFIG.reports_dir / ("annotations_human_union.csv" if pool_mode == "union" else "annotations_human.csv"))
    out_stats = stats_json or (DEFAULT_CONFIG.reports_dir / ("annotation_pool_union_stats.json" if pool_mode == "union" else "annotation_pool_stats.json"))
    qpath = queries_path or (DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json")

    if out_csv.exists() and not force:
        raise FileExistsError(
            f"{out_csv} existe déjà (protection des annotations existantes). "
            "Utilisez --force uniquement pour créer un nouveau fichier explicitement."
        )

    queries = json.loads(qpath.read_text(encoding="utf-8"))
    service = get_search_service()
    service.embedding_engine.local_files_only = True

    rng = random.Random(seed)
    engine_names = ["bm25", "semantic", "hybrid", "rrf"]
    rows: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    overlap_counts: Counter[int] = Counter()
    per_query_stats: list[dict[str, Any]] = []

    for q_idx, q in enumerate(queries):
        qid = q["query_id"]
        qtext = q["query"]
        qsplit = q.get("split", "unknown")

        bm25_ids = [r.candidate_id for r in service.search_detailed(qtext, top_k=10, mode="bm25").results]
        sem_ids = [r.candidate_id for r in service.search_detailed(qtext, top_k=10, mode="semantic").results]
        hyb_ids = [r.candidate_id for r in service.search_detailed(qtext, top_k=10, mode="hybrid", fusion_method="weighted", alpha=alpha).results]
        rrf_ids = [r.candidate_id for r in service.search_detailed(qtext, top_k=10, mode="hybrid", fusion_method="rrf", alpha=alpha).results]

        lists = {"bm25": bm25_ids, "semantic": sem_ids, "hybrid": hyb_ids, "rrf": rrf_ids}
        selected: list[str] = []
        selected_set: set[str] = set()

        if pool_mode == "union":
            # Union EXACTE des Top-K de tous les 4 moteurs (couverture 100 % des Top-K)
            for eng in engine_names:
                for cid in lists[eng][:candidates_per_query]:
                    if cid not in selected_set:
                        selected.append(cid)
                        selected_set.add(cid)
        else:
            # Tourniquet équilibré borné à `candidates_per_query`
            rotated = engine_names[q_idx % 4 :] + engine_names[: q_idx % 4]
            rank_ptr = 0
            while len(selected) < candidates_per_query and rank_ptr < 10:
                for eng in rotated:
                    cand_list = lists[eng]
                    if rank_ptr < len(cand_list):
                        cid = cand_list[rank_ptr]
                        if cid not in selected_set:
                            selected.append(cid)
                            selected_set.add(cid)
                            if len(selected) >= candidates_per_query:
                                break
                rank_ptr += 1

        bm25_top5 = set(bm25_ids[:candidates_per_query])
        sem_top5 = set(sem_ids[:candidates_per_query])
        hyb_top5 = set(hyb_ids[:candidates_per_query])
        rrf_top5 = set(rrf_ids[:candidates_per_query])
        for cid in selected:
            in_engines = int(cid in bm25_top5) + int(cid in sem_top5) + int(cid in hyb_top5) + int(cid in rrf_top5)
            overlap_counts[in_engines] += 1
            if cid in bm25_top5:
                source_counts["bm25_topk"] += 1
            if cid in sem_top5:
                source_counts["semantic_topk"] += 1
            if cid in hyb_top5:
                source_counts["hybrid_topk"] += 1
            if cid in rrf_top5:
                source_counts["rrf_topk"] += 1

        rng.shuffle(selected)
        for cid in selected:
            rows.append(
                {
                    "query_id": qid,
                    "split": qsplit,
                    "query": qtext,
                    "candidate_id": cid,
                    "relevance": "",
                    "justification": "",
                    "annotation_source": "pending_human_annotation",
                }
            )

        per_query_stats.append(
            {
                "query_id": qid,
                "split": qsplit,
                "pool_size": len(selected),
                "bm25_topk_covered": len(selected_set & bm25_top5),
                "semantic_topk_covered": len(selected_set & sem_top5),
                "hybrid_topk_covered": len(selected_set & hyb_top5),
                "rrf_topk_covered": len(selected_set & rrf_top5),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id", "split", "query", "candidate_id", "relevance", "justification", "annotation_source"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    stats = {
        "output_csv": str(out_csv),
        "pool_mode": pool_mode,
        "num_queries": len(queries),
        "candidates_per_query_k": candidates_per_query,
        "total_pairs": len(rows),
        "alpha_hybrid": alpha,
        "seed": seed,
        "pool_coverage_counts": dict(source_counts),
        "candidates_in_k_engines_topk": {str(k): v for k, v in sorted(overlap_counts.items())},
        "avg_topk_coverage_per_query": {
            "bm25": round(sum(x["bm25_topk_covered"] for x in per_query_stats) / len(per_query_stats), 2),
            "semantic": round(sum(x["semantic_topk_covered"] for x in per_query_stats) / len(per_query_stats), 2),
            "hybrid": round(sum(x["hybrid_topk_covered"] for x in per_query_stats) / len(per_query_stats), 2),
            "rrf": round(sum(x["rrf_topk_covered"] for x in per_query_stats) / len(per_query_stats), 2),
        },
        "recall_limitation": (
            "Le Recall@K calculé sur ce pool reste un Recall@K relatif au pool annoté "
            "(borne supérieure locale) et non un Recall@K exhaustif sur les 2 647 CV."
        ),
        "per_query": per_query_stats,
    }
    out_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Pool (%s) généré : %d paires dans %s", pool_mode, len(rows), out_csv)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Construire un pool équitable de paires à annoter.")
    parser.add_argument("--candidates-per-query", type=int, default=5)
    parser.add_argument("--mode", choices=["round_robin", "union"], default="union")
    parser.add_argument("--alpha", type=float, default=DEFAULT_CONFIG.default_alpha)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Écraser un fichier existant.")
    args = parser.parse_args()

    stats = build_fair_pool(
        candidates_per_query=args.candidates_per_query,
        pool_mode=args.mode,
        alpha=args.alpha,
        seed=args.seed,
        force=args.force,
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "per_query"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
