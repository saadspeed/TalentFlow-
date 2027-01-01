"""Construction de l'index vectoriel FAISS avec `intfloat/multilingual-e5-base`.

Usage depuis la racine du projet :
    python -m scripts.search.build_index
    python -m scripts.search.build_index --batch-size 32 --max-tokens 448 --overlap 64
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from src.search.config import DEFAULT_CONFIG
from src.search.data_loader import dataset_fingerprint, load_candidates
from src.search.embedding_engine import E5EmbeddingEngine
from src.search.faiss_index import FAISSIndexManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_search_index(
    *,
    source: str = "auto",
    batch_size: int = DEFAULT_CONFIG.batch_size,
    max_seq_length: int = DEFAULT_CONFIG.max_seq_length,
    max_tokens: int = DEFAULT_CONFIG.chunk_max_tokens,
    overlap_tokens: int = DEFAULT_CONFIG.chunk_overlap_tokens,
    chunk_mode: str = "full",
    local_files_only: bool = False,
    limit: int | None = None,
    output_dir: Path | str | None = None,
) -> dict:
    """Charge les CV, découpe les CV longs, génère les embeddings E5 et sauvegarde FAISS."""
    t_total = time.perf_counter()

    # Empêcher un index de développement (--limit) d'écraser l'index principal
    if limit is not None and limit > 0 and output_dir is None:
        target_models_dir = DEFAULT_CONFIG.project_root / "models" / "search_dev"
        logger.warning(
            "Option --limit=%d détectée : écriture redirigée vers %s afin de protéger l'index principal (%s).",
            limit,
            target_models_dir,
            DEFAULT_CONFIG.models_dir,
        )
    else:
        target_models_dir = Path(output_dir) if output_dir else DEFAULT_CONFIG.models_dir

    candidates = load_candidates(source=source, config=DEFAULT_CONFIG)
    if limit is not None and limit > 0:
        candidates = candidates[:limit]
    if not candidates:
        raise RuntimeError("Aucun candidat disponible pour construire l'index.")

    fingerprint = dataset_fingerprint(candidates)
    logger.info("Corpus chargé : %d candidats.", len(candidates))

    engine = E5EmbeddingEngine(
        model_name=DEFAULT_CONFIG.embedding_model_name,
        expected_dim=DEFAULT_CONFIG.embedding_dim,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        local_files_only=local_files_only,
    )
    engine.load_model()

    # Analyse des longueurs avec le tokenizer réel E5
    raw_texts = [c.resume_text for c in candidates]
    length_stats = engine.analyze_token_lengths(raw_texts)
    logger.info("Longueurs en tokens (tokenizer E5) : %s", length_stats)

    # Découpage des CV longs avec chevauchement (mode "full") ou premier segment (mode "head" rapide CPU)
    t_chunk = time.perf_counter()
    if chunk_mode == "head":
        from src.search.embedding_engine import PassageChunk

        chunks = [
            PassageChunk(
                candidate_id=c.candidate_id,
                chunk_index=0,
                total_chunks=1,
                text=c.resume_text,
                token_count=min(max_seq_length, len(c.resume_text.split())),
            )
            for c in candidates
        ]
    else:
        chunks = engine.build_candidate_chunks(
            candidates,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
    chunk_time_s = time.perf_counter() - t_chunk
    multi_chunk_candidates = len({c.candidate_id for c in chunks if c.total_chunks > 1})
    logger.info(
        "Segmentation (%s) terminée en %.2fs : %d segments pour %d candidats (%d CV multi-segments).",
        chunk_mode,
        chunk_time_s,
        len(chunks),
        len(candidates),
        multi_chunk_candidates,
    )

    # Génération des embeddings E5 (préfixe `passage: `, normalisation L2, float32)
    t_embed = time.perf_counter()
    passages = [ch.text for ch in chunks]
    embeddings = engine.encode_passages(
        passages,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    embed_time_s = time.perf_counter() - t_embed
    logger.info(
        "Embeddings générés en %.2fs : shape=%s, dtype=%s.",
        embed_time_s,
        embeddings.shape,
        embeddings.dtype,
    )

    # Mapping segment -> candidate_id + métadonnées légères (sans texte complet du CV)
    cat_by_id = {c.candidate_id: c.category for c in candidates}
    mapping = [
        {
            "vector_id": idx,
            "candidate_id": ch.candidate_id,
            "category": cat_by_id.get(ch.candidate_id),
            "chunk_index": ch.chunk_index,
            "total_chunks": ch.total_chunks,
            "token_count": ch.token_count,
        }
        for idx, ch in enumerate(chunks)
    ]

    metadata = {
        **fingerprint,
        "chunk_mode": chunk_mode,
        "max_seq_length": max_seq_length,
        "chunk_max_tokens": max_tokens,
        "chunk_overlap_tokens": overlap_tokens,
        "multi_chunk_candidates": multi_chunk_candidates,
        "token_length_stats": length_stats,
        "device": engine.device,
        "batch_size": batch_size,
        "embedding_time_s": round(embed_time_s, 3),
    }

    # Construction et sauvegarde de l'index FAISS
    t_faiss = time.perf_counter()
    manager = FAISSIndexManager(dimension=DEFAULT_CONFIG.embedding_dim, config=DEFAULT_CONFIG)
    manager.build(embeddings, mapping, metadata=metadata)
    faiss_build_s = time.perf_counter() - t_faiss
    manager.metadata["faiss_build_time_s"] = round(faiss_build_s, 4)

    paths = manager.save(target_models_dir)
    sizes = manager.get_artifact_sizes(target_models_dir)
    total_time_s = time.perf_counter() - t_total

    summary = {
        "status": "success",
        "model_name": DEFAULT_CONFIG.embedding_model_name,
        "dimension": DEFAULT_CONFIG.embedding_dim,
        "device": engine.device,
        "num_candidates": len(candidates),
        "num_vectors": int(embeddings.shape[0]),
        "multi_chunk_candidates": multi_chunk_candidates,
        "token_length_stats": length_stats,
        "timings_s": {
            "chunking": round(chunk_time_s, 3),
            "embedding": round(embed_time_s, 3),
            "faiss_build": round(faiss_build_s, 4),
            "total": round(total_time_s, 3),
        },
        "artifact_sizes_bytes": sizes,
        "artifacts": {k: str(v) for k, v in paths.items()},
    }

    DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = DEFAULT_CONFIG.reports_dir / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Résumé sauvegardé dans %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Construire l'index FAISS E5 de TalentFlow AI.")
    parser.add_argument("--source", choices=["auto", "csv", "postgres"], default="auto")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_CONFIG.max_seq_length)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_CONFIG.chunk_max_tokens)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CONFIG.chunk_overlap_tokens)
    parser.add_argument("--chunk-mode", choices=["full", "head"], default="full")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Limiter le nombre de CV (redirige vers models/search_dev/).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Répertoire de sortie explicite des artefacts.")
    args = parser.parse_args()

    result = build_search_index(
        source=args.source,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap,
        chunk_mode=args.chunk_mode,
        local_files_only=args.local_files_only,
        limit=args.limit,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
