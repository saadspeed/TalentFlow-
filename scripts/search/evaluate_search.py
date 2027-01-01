"""Évaluation comparative BM25 vs E5+FAISS vs Hybride (pondérée et RRF).

IMPORTANT :
En l'absence d'annotations humaines complètes, ce script produit :
1. Une évaluation indirecte provisoire basée sur la cohérence de catégorie
   (clairement étiquetée `indirect_category_proxy`, jamais présentée comme
   vérité terrain humaine définitive).
2. Un balayage de `alpha` sur le split de validation (`val`, 10 requêtes).
3. Une évaluation comparative sur le split de test (`test`, 20 requêtes).
4. Un fichier d'annotation humain prêt à compléter : `reports/search/annotations_template.csv`.
5. Des graphiques et tableaux sauvegardés dans `reports/search/`.

Usage depuis la racine du projet :
    python -m scripts.search.evaluate_search
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.search.config import DEFAULT_CONFIG
from src.search.evaluation import category_precision_at_k, summarize_latencies
from src.search.search_service import CandidateSearchService, get_search_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_benchmark_queries(path: Path | None = None) -> list[dict[str, Any]]:
    qpath = path or (DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json")
    return json.loads(qpath.read_text(encoding="utf-8"))


def evaluate_proxy_by_category(
    service: CandidateSearchService,
    queries: list[dict[str, Any]],
    *,
    mode: str,
    alpha: float = 0.65,
    fusion_method: str = "weighted",
    top_k: int = 10,
) -> dict[str, Any]:
    """Évaluation indirecte provisoire par catégorie (ne remplace pas des annotations humaines)."""
    p5_list, p10_list, hit5_list, hit10_list, mrr_list, latencies = [], [], [], [], [], []

    for q in queries:
        expected = set(q["expected_categories"])
        t0 = time.perf_counter()
        resp = service.search_detailed(
            q["query"],
            top_k=top_k,
            mode=mode,  # type: ignore[arg-type]
            alpha=alpha,
            fusion_method=fusion_method,  # type: ignore[arg-type]
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        cats = [r.category for r in resp.results]
        p5 = category_precision_at_k(cats, expected, 5)
        p10 = category_precision_at_k(cats, expected, 10)
        p5_list.append(p5)
        p10_list.append(p10)
        hit5_list.append(1.0 if any(c in expected for c in cats[:5]) else 0.0)
        hit10_list.append(1.0 if any(c in expected for c in cats[:10]) else 0.0)

        rr = 0.0
        for rank, c in enumerate(cats, start=1):
            if c in expected:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)

    return {
        "mode": mode,
        "fusion_method": fusion_method,
        "alpha": alpha,
        "num_queries": len(queries),
        "evaluation_type": "indirect_category_proxy",
        "proxy_precision_at_5": round(float(np.mean(p5_list)), 4),
        "proxy_precision_at_10": round(float(np.mean(p10_list)), 4),
        "proxy_hit_rate_at_5": round(float(np.mean(hit5_list)), 4),
        "proxy_hit_rate_at_10": round(float(np.mean(hit10_list)), 4),
        "proxy_mrr": round(float(np.mean(mrr_list)), 4),
        "latency": {k: round(v, 3) if isinstance(v, float) else v for k, v in summarize_latencies(latencies).items()},
    }


def export_annotation_template(
    service: CandidateSearchService,
    queries: list[dict[str, Any]],
    output_path: Path,
    *,
    candidates_per_query: int = 5,
) -> Path:
    """Génère un gabarit CSV vide d'annotation humaine (aucun label auto-rempli)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "query",
        "candidate_id",
        "relevance",
        "justification",
        "annotation_source",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q in queries:
            resp = service.search_detailed(q["query"], top_k=candidates_per_query, mode="bm25")
            for r in resp.results:
                writer.writerow(
                    {
                        "query_id": q["query_id"],
                        "query": q["query"],
                        "candidate_id": r.candidate_id,
                        "relevance": "",  # À annoter manuellement (0, 1 ou 2)
                        "justification": "",
                        "annotation_source": "pending_human_annotation",
                    }
                )
    return output_path


def generate_plots(
    alpha_sweep: list[dict[str, Any]],
    test_results: list[dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Balayage alpha (validation)
    if alpha_sweep:
        alphas = [row["alpha"] for row in alpha_sweep]
        p5 = [row["proxy_precision_at_5"] for row in alpha_sweep]
        p10 = [row["proxy_precision_at_10"] for row in alpha_sweep]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(alphas, p5, marker="o", label="Proxy P@5 (catégorie)", color="#2563eb")
        ax.plot(alphas, p10, marker="s", label="Proxy P@10 (catégorie)", color="#0ea5e9")
        ax.set_xlabel("alpha (poids sémantique E5)")
        ax.set_ylabel("Score proxy (validation)")
        ax.set_title("Influence du paramètre alpha — Split Validation (provisoire)")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()
        p_alpha = out_dir / "alpha_sweep_validation.png"
        plt.savefig(p_alpha, dpi=150)
        plt.close(fig)
        generated.append(str(p_alpha))

    # 2. Comparaison méthodes (test)
    if test_results:
        labels = [r["label"] for r in test_results]
        p5 = [r["proxy_precision_at_5"] for r in test_results]
        p10 = [r["proxy_precision_at_10"] for r in test_results]
        mrr = [r["proxy_mrr"] for r in test_results]
        x = np.arange(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(x - w, p5, w, label="Proxy P@5", color="#2563eb")
        ax.bar(x, p10, w, label="Proxy P@10", color="#0ea5e9")
        ax.bar(x + w, mrr, w, label="Proxy MRR", color="#10b981")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score proxy (catégorie)")
        ax.set_title("Comparaison des moteurs — Split Test (évaluation indirecte provisoire)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()
        p_cmp = out_dir / "methods_comparison_test.png"
        plt.savefig(p_cmp, dpi=150)
        plt.close(fig)
        generated.append(str(p_cmp))

        # 3. Latence moyenne & P95
        lat_mean = [r["latency"]["mean_ms"] for r in test_results]
        lat_p95 = [r["latency"]["p95_ms"] for r in test_results]
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.bar(x - 0.18, lat_mean, 0.35, label="Moyenne (ms)", color="#f59e0b")
        ax.bar(x + 0.18, lat_p95, 0.35, label="P95 (ms)", color="#ef4444")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_ylabel("Latence (ms)")
        ax.set_title("Latence par requête — Split Test")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()
        p_lat = out_dir / "latency_comparison.png"
        plt.savefig(p_lat, dpi=150)
        plt.close(fig)
        generated.append(str(p_lat))

    return generated


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Évaluer BM25, E5+FAISS et la recherche hybride.")
    parser.add_argument("--local-files-only", action="store_true", help="Forcer le cache local E5.")
    args = parser.parse_args()

    service = get_search_service()
    if args.local_files_only:
        service.embedding_engine.local_files_only = True
    queries = load_benchmark_queries()
    val_queries = [q for q in queries if q["split"] == "val"]
    test_queries = [q for q in queries if q["split"] == "test"]

    out_dir = DEFAULT_CONFIG.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export du fichier d'annotation humaine (vierge de labels)
    ann_path = export_annotation_template(service, queries, out_dir / "annotations_template.csv")

    # Mesure explicite de la latence à froid avant les sweeps à chaud
    cold_warmup_ms = 0.0
    if service.faiss_ready:
        t_cold = time.perf_counter()
        service.search_detailed("warmup python sql", top_k=1, mode="semantic")
        cold_warmup_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

    alpha_sweep: list[dict[str, Any]] = []
    best_alpha = DEFAULT_CONFIG.default_alpha
    if service.faiss_ready:
        for alpha in [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0]:
            res = evaluate_proxy_by_category(
                service, val_queries, mode="hybrid", alpha=alpha, fusion_method="weighted"
            )
            alpha_sweep.append(res)
        best_row = max(
            alpha_sweep,
            key=lambda r: (r["proxy_precision_at_5"], r["proxy_mrr"]),
        )
        best_alpha = float(best_row["alpha"])
        logger.info("Meilleur alpha sur validation (proxy) : %.2f", best_alpha)

    test_results: list[dict[str, Any]] = []
    r_bm25 = evaluate_proxy_by_category(service, test_queries, mode="bm25")
    r_bm25["label"] = "BM25Okapi"
    test_results.append(r_bm25)

    if service.faiss_ready:
        r_sem = evaluate_proxy_by_category(service, test_queries, mode="semantic")
        r_sem["label"] = "E5 + FAISS"
        test_results.append(r_sem)

        r_hyb = evaluate_proxy_by_category(
            service, test_queries, mode="hybrid", alpha=best_alpha, fusion_method="weighted"
        )
        r_hyb["label"] = f"Hybride pondéré (α={best_alpha})"
        test_results.append(r_hyb)

        r_rrf = evaluate_proxy_by_category(
            service, test_queries, mode="hybrid", alpha=best_alpha, fusion_method="rrf"
        )
        r_rrf["label"] = f"Hybride RRF (α={best_alpha})"
        test_results.append(r_rrf)

    plots = generate_plots(alpha_sweep, test_results, out_dir)
    report = {
        "note": (
            "Évaluation indirecte provisoire basée sur la catégorie des CV. "
            "Les annotations humaines (annotations_template.csv) restent nécessaires "
            "pour une évaluation scientifique définitive (Recall@5 / Precision@K / NDCG@10)."
        ),
        "num_queries_total": len(queries),
        "num_queries_val": len(val_queries),
        "num_queries_test": len(test_queries),
        "faiss_ready": service.faiss_ready,
        "cold_warmup_ms": cold_warmup_ms,
        "latency_note": "Les latences de validation et test sont mesurées à chaud après préchauffage du modèle E5.",
        "selected_alpha_from_val": best_alpha,
        "alpha_sweep_validation": alpha_sweep,
        "test_comparison": test_results,
        "annotation_template": str(ann_path),
        "plots": plots,
    }

    out_json = out_dir / "evaluation_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport d'évaluation écrit dans %s", out_json)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
