"""Gestion de l'index vectoriel FAISS (`faiss.IndexFlatIP`) et de ses métadonnées.

Utilise des vecteurs float32 normalisés L2 afin que le produit scalaire (Inner Product)
soit exactement égal à la similarité cosinus.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np

from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.embedding_engine import l2_normalize
from src.search.text_processing import normalize_category_value

logger = logging.getLogger(__name__)


class FAISSIndexManager:
    """Construction, recherche, sauvegarde, rechargement et vérification d'un index FAISS."""

    def __init__(
        self,
        dimension: int = DEFAULT_CONFIG.embedding_dim,
        *,
        config: SearchConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self.dimension = int(dimension)
        self.index: faiss.IndexFlatIP | None = None
        self.embeddings: np.ndarray | None = None
        self.mapping: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}

    def build(
        self,
        embeddings: np.ndarray,
        mapping: list[dict[str, Any]],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Construit un index `faiss.IndexFlatIP` à partir d'embeddings normalisés."""
        vectors = l2_normalize(np.asarray(embeddings, dtype=np.float32))
        if vectors.ndim != 2:
            raise ValueError(f"Les embeddings doivent être une matrice 2D, reçu : {vectors.shape}")
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension incompatible : {vectors.shape[1]} (attendue : {self.dimension})"
            )
        if vectors.shape[0] != len(mapping):
            raise ValueError(
                f"Incohérence entre le nombre de vecteurs ({vectors.shape[0]}) "
                f"et le mapping ({len(mapping)})."
            )

        index = faiss.IndexFlatIP(self.dimension)
        if vectors.shape[0] > 0:
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))

        self.index = index
        self.embeddings = vectors
        self.mapping = list(mapping)

        unique_candidates = {str(item["candidate_id"]) for item in self.mapping}
        base_meta: dict[str, Any] = {
            "schema_version": self.config.index_schema_version,
            "index_type": "IndexFlatIP",
            "metric": "cosine_via_normalized_ip",
            "model_name": self.config.embedding_model_name,
            "dimension": self.dimension,
            "num_vectors": int(vectors.shape[0]),
            "num_candidates": len(unique_candidates),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            base_meta.update(metadata)
        self.metadata = base_meta

        logger.info(
            "Index FAISS construit : %d vecteurs (%d candidats uniques, dim=%d).",
            vectors.shape[0],
            len(unique_candidates),
            self.dimension,
        )

    def save(self, models_dir: Path | str | None = None) -> dict[str, Path]:
        """Sauvegarde localement `faiss.index`, `embeddings.npy`, `mapping.json` et `metadata.json`."""
        if self.index is None or self.embeddings is None:
            raise RuntimeError("Aucun index FAISS en mémoire à sauvegarder.")

        out_dir = Path(models_dir) if models_dir else self.config.models_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        index_path = out_dir / "faiss.index"
        embeddings_path = out_dir / "embeddings.npy"
        mapping_path = out_dir / "mapping.json"
        metadata_path = out_dir / "metadata.json"

        faiss.write_index(self.index, str(index_path))
        np.save(str(embeddings_path), self.embeddings.astype(np.float32, copy=False))
        mapping_path.write_text(json.dumps(self.mapping, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.info("Artefacts FAISS sauvegardés dans %s", out_dir)
        return {
            "index": index_path,
            "embeddings": embeddings_path,
            "mapping": mapping_path,
            "metadata": metadata_path,
        }

    def load(self, models_dir: Path | str | None = None, *, load_embeddings: bool = False) -> None:
        """Recharge un index FAISS sauvegardé et valide son intégrité."""
        in_dir = Path(models_dir) if models_dir else self.config.models_dir
        index_path = in_dir / "faiss.index"
        embeddings_path = in_dir / "embeddings.npy"
        mapping_path = in_dir / "mapping.json"
        metadata_path = in_dir / "metadata.json"

        for required in (index_path, mapping_path, metadata_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Artefact FAISS manquant : {required}. "
                    "Exécutez `python -m scripts.search.build_index` pour générer l'index."
                )

        index = faiss.read_index(str(index_path))
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if index.ntotal != len(mapping):
            raise ValueError(
                f"Index FAISS corrompu : {index.ntotal} vecteurs vs {len(mapping)} entrées dans mapping.json."
            )
        if int(index.d) != self.dimension:
            raise ValueError(
                f"Dimension de l'index incompatible : {index.d} (attendue : {self.dimension})."
            )
        if "dimension" in metadata and int(metadata["dimension"]) != self.dimension:
            raise ValueError(
                f"Métadonnées incompatibles : dimension={metadata['dimension']} (attendue : {self.dimension})."
            )
        if "num_vectors" in metadata and int(metadata["num_vectors"]) != int(index.ntotal):
            raise ValueError(
                f"Métadonnées incompatibles : num_vectors={metadata['num_vectors']} vs index.ntotal={index.ntotal}."
            )

        self.index = index
        self.mapping = mapping
        self.metadata = metadata
        if load_embeddings and embeddings_path.exists():
            self.embeddings = np.load(str(embeddings_path)).astype(np.float32, copy=False)

        logger.info(
            "Index FAISS chargé depuis %s : %d vecteurs (%d candidats uniques).",
            in_dir,
            index.ntotal,
            metadata.get("num_candidates", 0),
        )

    def is_stale(
        self,
        *,
        expected_model_name: str | None = None,
        expected_dim: int | None = None,
        expected_num_candidates: int | None = None,
        expected_corpus_sha256: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Vérifie si l'index chargé est obsolète par rapport au modèle ou au corpus."""
        reasons: list[str] = []
        if self.index is None or not self.metadata:
            return True, ["Index non chargé ou métadonnées absentes."]

        model_name = expected_model_name or self.config.embedding_model_name
        dim = expected_dim or self.config.embedding_dim

        if self.metadata.get("schema_version") != self.config.index_schema_version:
            reasons.append(
                f"Version de schéma différente ({self.metadata.get('schema_version')} vs {self.config.index_schema_version})."
            )
        if self.metadata.get("model_name") != model_name:
            reasons.append(
                f"Modèle différent ({self.metadata.get('model_name')} vs {model_name})."
            )
        if int(self.metadata.get("dimension", -1)) != int(dim):
            reasons.append(
                f"Dimension différente ({self.metadata.get('dimension')} vs {dim})."
            )
        if expected_num_candidates is not None and int(self.metadata.get("num_candidates", -1)) != int(expected_num_candidates):
            reasons.append(
                f"Nombre de candidats différent ({self.metadata.get('num_candidates')} vs {expected_num_candidates})."
            )
        if expected_corpus_sha256 is not None and self.metadata.get("corpus_sha256") != expected_corpus_sha256:
            reasons.append("Empreinte du corpus (SHA-256) modifiée.")

        return len(reasons) > 0, reasons

    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 10,
        category: str | None = None,
        allowed_candidate_ids: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Recherche sémantique Top K avec agrégation max par `candidate_id` (sans doublon)."""
        if self.index is None or self.index.ntotal == 0 or top_k <= 0:
            return []

        q = l2_normalize(np.asarray(query_embedding, dtype=np.float32))
        if q.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension du vecteur requête invalide : {q.shape[1]} (attendue : {self.dimension})."
            )

        norm_category = normalize_category_value(category)
        allowed_set = set(allowed_candidate_ids) if allowed_candidate_ids is not None else None

        # Lorsque des filtres sont actifs ou que des CV ont plusieurs segments,
        # on récupère tous les vecteurs pour garantir un Top K exact sans perte.
        n_total = self.index.ntotal
        has_filter = norm_category is not None or allowed_set is not None
        if has_filter:
            n_fetch = n_total
        else:
            n_fetch = min(n_total, max(top_k * 4, 100))

        scores, indices = self.index.search(np.ascontiguousarray(q, dtype=np.float32), n_fetch)

        best_by_candidate: dict[str, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.mapping):
                continue
            meta = self.mapping[int(idx)]
            cid = str(meta["candidate_id"])
            if allowed_set is not None and cid not in allowed_set:
                continue
            if norm_category is not None and normalize_category_value(meta.get("category")) != norm_category:
                continue

            val = float(score)
            if not np.isfinite(val):
                val = 0.0
            # Agrégation MAX entre les segments d'un même CV
            prev = best_by_candidate.get(cid)
            if prev is None or val > prev:
                best_by_candidate[cid] = val

            # Early stop uniquement sans filtre lorsque nous avons assez de candidats distincts
            if not has_filter and len(best_by_candidate) >= top_k and n_fetch == n_total:
                break

        ranked = sorted(best_by_candidate.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

    def get_artifact_sizes(self, models_dir: Path | str | None = None) -> dict[str, int]:
        """Retourne la taille en octets des artefacts locaux."""
        in_dir = Path(models_dir) if models_dir else self.config.models_dir
        sizes: dict[str, int] = {}
        for name in ("faiss.index", "embeddings.npy", "mapping.json", "metadata.json"):
            p = in_dir / name
            sizes[name] = p.stat().st_size if p.exists() else 0
        sizes["total_bytes"] = sum(sizes.values())
        return sizes
