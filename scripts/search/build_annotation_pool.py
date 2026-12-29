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
    alpha: float = 0.85,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    out_csv = output_csv or (DEFAULT_CONFIG.reports_dir / "annotations_human.csv")
    out_stats = stats_json or (DEFAULT_CONFIG.reports_dir / "annotation_pool_stats.json")
    qpath = queries_path or (DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json")

    if out_csv.exists() and not force:
        raise FileExistsError(
            f"{out_csv} existe déjà (pour protéger vos annotations). "
            "Utilisez --force uniquement si vous voulez réinitialiser le fichier."
        )

    queries = json.loads(qpath.read_text(encoding="utf-8"))
    service = get_search_service()
    service.embedding_engine.local_files_only = True

    rng = random.Random(seed)
    engine_names = ["bm25", "semantic", "hybrid"]
    rows: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    overlap_counts: Counter[int] = Counter()
    per_query_stats: list[dict[str, Any]] = []

    for q_idx, q in enumerate(queries):
        qid = q["query_id"]
        qtext = q["query"]

        bm25_ids = [
            r.candidate_id
            for r in service.search_detailed(qtext, top_k=10, mode="bm25").results
        ]
        sem_ids = [
            r.candidate_id
            for r in service.search_detailed(qtext, top_k=10, mode="semantic").results
        ]
        hyb_ids = [
            r.candidate_id
            for r in service.search_detailed(qtext, top_k=10, mode="hybrid", alpha=alpha).results
        ]

        lists = {"bm25": bm25_ids, "semantic": sem_ids, "hybrid": hyb_ids}
        # Rotation du moteur prioritaire selon la requête pour éliminer tout biais
        rotated = engine_names[q_idx % 3 :] + engine_names[: q_idx % 3]

        selected: list[str] = []
        selected_set: set[str] = set()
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

        # Compter dans quels Top-5 apparaît chaque candidat du pool
        bm25_top5 = set(bm25_ids[:5])
        sem_top5 = set(sem_ids[:5])
        hyb_top5 = set(hyb_ids[:5])
        for cid in selected:
            in_engines = int(cid in bm25_top5) + int(cid in sem_top5) + int(cid in hyb_top5)
            overlap_counts[in_engines] += 1
            if cid in bm25_top5:
                source_counts["bm25_top5"] += 1
            if cid in sem_top5:
                source_counts["semantic_top5"] += 1
            if cid in hyb_top5:
                source_counts["hybrid_top5"] += 1

        # Mélange aléatoire déterministe : annotation strictement en aveugle
        rng.shuffle(selected)
        for cid in selected:
            rows.append(
                {
                    "query_id": qid,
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
                "pool_size": len(selected),
                "bm25_top5_covered": len(selected_set & bm25_top5),
                "semantic_top5_covered": len(selected_set & sem_top5),
                "hybrid_top5_covered": len(selected_set & hyb_top5),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "query",
        "candidate_id",
        "relevance",
        "justification",
        "annotation_source",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    stats = {
        "output_csv": str(out_csv),
        "num_queries": len(queries),
        "candidates_per_query": candidates_per_query,
        "total_pairs": len(rows),
        "alpha_hybrid": alpha,
        "seed": seed,
        "pool_coverage_counts": dict(source_counts),
        "candidates_in_k_engines_top5": {str(k): v for k, v in sorted(overlap_counts.items())},
        "avg_top5_coverage_per_query": {
            "bm25": round(sum(x["bm25_top5_covered"] for x in per_query_stats) / len(per_query_stats), 2),
            "semantic": round(sum(x["semantic_top5_covered"] for x in per_query_stats) / len(per_query_stats), 2),
            "hybrid": round(sum(x["hybrid_top5_covered"] for x in per_query_stats) / len(per_query_stats), 2),
        },
        "recall_limitation": (
            "Le pool couvre 5 candidats par requête (150 paires sur 2 647 × 30 = 79 410 paires possibles). "
            "Le Recall@5 calculé sur ces annotations est un Recall@5 relatif au pool annoté "
            "(borne supérieure par rapport aux pertinents identifiés dans le pool), et non un Recall@5 "
            "exhaustif sur l'ensemble des 2 647 CV."
        ),
        "per_query": per_query_stats,
    }
    out_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Pool équitable généré : %d paires dans %s", len(rows), out_csv)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Construire un pool équitable de 150 paires à annoter.")
    parser.add_argument("--candidates-per-query", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Écraser un fichier existant.")
    args = parser.parse_args()

    stats = build_fair_pool(
        candidates_per_query=args.candidates_per_query,
        alpha=args.alpha,
        seed=args.seed,
        force=args.force,
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "per_query"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
