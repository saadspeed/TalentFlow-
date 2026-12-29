"""Script de démonstration du moteur de recherche intelligente (Module 2).

Usage depuis la racine du projet :
    python -m scripts.search.demo_search
    python -m scripts.search.demo_search --query "Développeur Python avec SQL" --top-k 5
"""

from __future__ import annotations

import argparse
import json

from src.search import get_search_service, search_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Démonstration du moteur de recherche TalentFlow AI.")
    parser.add_argument("--query", type=str, default="Développeur Python avec SQL et expérience backend")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["all", "bm25", "semantic", "hybrid"], default="all")
    parser.add_argument("--local-files-only", action="store_true", help="Forcer le cache local E5.")
    args = parser.parse_args()

    filters = {"category": args.category} if args.category else None
    service = get_search_service()
    if args.local_files_only:
        service.embedding_engine.local_files_only = True

    print("=" * 72)
    print(f"Requête : {args.query}")
    print(f"Filtres : {filters}")
    print(f"Candidats indexés : {service.num_candidates} | FAISS prêt : {service.faiss_ready}")
    print("=" * 72)

    if args.mode == "all":
        modes = ["bm25", "semantic", "hybrid"] if service.faiss_ready else ["bm25"]
    else:
        modes = [args.mode]
    for mode in modes:
        resp = service.search_detailed(args.query, filters=filters, top_k=args.top_k, mode=mode)
        print(f"\n--- Mode : {mode.upper()} (latence : {resp.latency_ms:.1f} ms) ---")
        for item in resp.results:
            print(
                f"  #{item.rank} {item.candidate_id} | cat={item.category} "
                f"| score={item.score:.4f} | skills={item.matched_skills}"
            )
            print(f"      -> {item.explanation}")

    print("\n--- Sortie Contrat C (`search_candidates`) ---")
    contract_c = search_candidates(query=args.query, filters=filters, top_k=args.top_k)
    print(json.dumps(contract_c, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
