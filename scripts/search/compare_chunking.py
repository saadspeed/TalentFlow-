"""Comparaison scientifique : chunking complet (448/64) vs mode tête 256 tokens.

Sur le corpus complet (2 647 CV) :
- Calcule les statistiques exactes de segmentation et de couverture des tokens.
Sur un échantillon stratifié réel (par défaut 60 CV répartis entre les catégories
cibles des requêtes de test + quelques CV très longs > 1000 tokens) :
- Encode réellement chaque CV avec `intfloat/multilingual-e5-base` dans les deux modes :
  1. `head_256` : premier bloc limité à 256 tokens.
  2. `full_448_64` : découpage complet avec chevauchement (448 tokens, overlap 64) + agrégation MAX.
- Compare les classements Top K, la couverture et la latence réelle.

Usage depuis la racine du projet :
    python -m scripts.search.compare_chunking
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.search.config import DEFAULT_CONFIG
from src.search.data_loader import load_candidates_from_csv
from src.search.embedding_engine import E5EmbeddingEngine
from src.search.evaluation import category_precision_at_k
from src.search.faiss_index import FAISSIndexManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_chunking_comparison(*, sample_per_category: int = 3, max_sample: int = 72) -> dict[str, Any]:
    candidates = load_candidates_from_csv(DEFAULT_CONFIG.resumes_csv_path)
    engine = E5EmbeddingEngine(
        model_name=DEFAULT_CONFIG.embedding_model_name,
        expected_dim=DEFAULT_CONFIG.embedding_dim,
        max_seq_length=512,
        local_files_only=True,
    )
    engine.load_model()

    # 1. Statistiques exactes de segmentation sur TOUS les 2 647 CV
    t0 = time.perf_counter()
    full_chunks_all = engine.build_candidate_chunks(candidates, max_tokens=448, overlap_tokens=64)
    full_chunk_time_s = time.perf_counter() - t0

    multi_chunk_cands = len({c.candidate_id for c in full_chunks_all if c.total_chunks > 1})
    max_chunks_single_cv = max(c.total_chunks for c in full_chunks_all)
    avg_chunks = len(full_chunks_all) / len(candidates)

    corpus_stats = {
        "num_candidates": len(candidates),
        "head_256_vectors": len(candidates),
        "full_448_64_vectors": len(full_chunks_all),
        "multi_chunk_candidates": multi_chunk_cands,
        "pct_multi_chunk": round(multi_chunk_cands / len(candidates) * 100.0, 2),
        "avg_chunks_per_candidate": round(avg_chunks, 2),
        "max_chunks_single_cv": max_chunks_single_cv,
        "chunking_time_full_corpus_s": round(full_chunk_time_s, 3),
    }

    # 2. Échantillon stratifié réel couvrant les catégories de requêtes
    by_cat: dict[str, list] = {}
    for c in candidates:
        cat = c.category or "UNKNOWN"
        by_cat.setdefault(cat, []).append(c)

    sample = []
    for cat in sorted(by_cat.keys()):
        # Trier par longueur décroissante pour inclure des CV longs réalistes
        cat_cands = sorted(by_cat[cat], key=lambda x: -len(x.resume_text))
        sample.extend(cat_cands[:sample_per_category])
        if len(sample) >= max_sample:
            break
    sample = sample[:max_sample]
    logger.info("Échantillon stratifié : %d CV réels (%d catégories).", len(sample), len({c.category for c in sample}))

    # Mode A : head_256 (adapter RÉELLEMENT max_seq_length à 256 et le vérifier)
    engine_head = E5EmbeddingEngine(max_seq_length=256, local_files_only=True)
    engine_head._model = engine._model
    engine_head._tokenizer = engine._tokenizer
    engine_head._device = engine._device
    engine_head._model.max_seq_length = 256
    assert int(engine_head._model.max_seq_length) == 256, "max_seq_length non appliqué pour head_256"

    t_h = time.perf_counter()
    embs_head = engine_head.encode_passages([c.resume_text for c in sample], batch_size=32)
    head_embed_s = time.perf_counter() - t_h

    mgr_head = FAISSIndexManager(dimension=768)
    mgr_head.build(
        embs_head,
        [{"vector_id": i, "candidate_id": c.candidate_id, "category": c.category} for i, c in enumerate(sample)],
    )

    # Mode B : full_448_64 (restaurer et vérifier max_seq_length=512 avant encodage)
    engine.max_seq_length = 512
    engine._model.max_seq_length = 512
    assert int(engine._model.max_seq_length) == 512, "max_seq_length non restauré pour full_448_64"
    chunks_sample = engine.build_candidate_chunks(sample, max_tokens=448, overlap_tokens=64)
    cat_by_id = {c.candidate_id: c.category for c in sample}
    t_f = time.perf_counter()
    embs_full = engine.encode_passages([ch.text for ch in chunks_sample], batch_size=32)
    full_embed_s = time.perf_counter() - t_f

    mgr_full = FAISSIndexManager(dimension=768)
    mgr_full.build(
        embs_full,
        [
            {
                "vector_id": i,
                "candidate_id": ch.candidate_id,
                "category": cat_by_id.get(ch.candidate_id),
                "chunk_index": ch.chunk_index,
                "total_chunks": ch.total_chunks,
            }
            for i, ch in enumerate(chunks_sample)
        ],
    )

    # 3. Comparaison sur les 20 requêtes de test
    qpath = DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json"
    test_queries = [q for q in json.loads(qpath.read_text(encoding="utf-8")) if q["split"] == "test"]
    sample_cats = {c.category for c in sample}

    head_p5, full_p5, head_mrr, full_mrr, overlaps = [], [], [], [], []
    for q in test_queries:
        exp = set(q["expected_categories"])
        if not (exp & sample_cats):
            continue
        q_emb = engine.encode_queries(q["query"])
        r_head = mgr_head.search(q_emb, top_k=5)
        r_full = mgr_full.search(q_emb, top_k=5)

        ids_h = [cid for cid, _ in r_head]
        ids_f = [cid for cid, _ in r_full]
        cats_h = [cat_by_id.get(cid) for cid in ids_h]
        cats_f = [cat_by_id.get(cid) for cid in ids_f]

        head_p5.append(category_precision_at_k(cats_h, exp, 5))
        full_p5.append(category_precision_at_k(cats_f, exp, 5))
        head_mrr.append(next((1.0 / i for i, c in enumerate(cats_h, 1) if c in exp), 0.0))
        full_mrr.append(next((1.0 / i for i, c in enumerate(cats_f, 1) if c in exp), 0.0))
        overlaps.append(len(set(ids_h) & set(ids_f)) / 5.0)

    # Projection sur les 2 647 CV complets
    proj_head_min = (head_embed_s / len(sample)) * len(candidates) / 60.0
    proj_full_min = (full_embed_s / len(chunks_sample)) * len(full_chunks_all) / 60.0

    result = {
        "corpus_chunking_stats": corpus_stats,
        "sample_benchmark": {
            "sample_candidates": len(sample),
            "sample_full_chunks": len(chunks_sample),
            "queries_evaluated": len(head_p5),
            "head_256": {
                "embed_time_s": round(head_embed_s, 2),
                "projected_full_corpus_min": round(proj_head_min, 1),
                "proxy_precision_at_5": round(float(np.mean(head_p5)), 4),
                "proxy_mrr": round(float(np.mean(head_mrr)), 4),
            },
            "full_448_64": {
                "embed_time_s": round(full_embed_s, 2),
                "projected_full_corpus_min": round(proj_full_min, 1),
                "proxy_precision_at_5": round(float(np.mean(full_p5)), 4),
                "proxy_mrr": round(float(np.mean(full_mrr)), 4),
            },
            "mean_top5_overlap": round(float(np.mean(overlaps)), 4),
        },
        "note": (
            "Comparaison réelle sur un échantillon stratifié couvrant les 24 catégories du corpus. "
            "Permet de mesurer objectivement l'apport du chunking complet face au coût CPU."
        ),
    }

    DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_CONFIG.reports_dir / "chunking_comparison.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Comparaison sauvegardée dans %s", out_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparer chunking complet vs mode 256 tokens.")
    parser.add_argument("--sample-per-category", type=int, default=3)
    parser.add_argument("--max-sample", type=int, default=72)
    args = parser.parse_args()
    res = run_chunking_comparison(
        sample_per_category=args.sample_per_category,
        max_sample=args.max_sample,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
