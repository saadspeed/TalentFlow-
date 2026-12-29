"""Moteur d'embeddings sémantiques partagé basé sur `intfloat/multilingual-e5-base`.

Fonctionnalités clés :
- Respect strict des préfixes E5 : `query: ` et `passage: `.
- Chargement unique du modèle (cache mémoire + cache local Hugging Face).
- Encodage par batch, normalisation L2, float32, vérification de la dimension 768.
- Détection automatique GPU/CPU.
- Découpage (chunking) des CV longs avec chevauchement et conservation du mapping
  vers `candidate_id` afin de ne perdre aucune information et d'éviter les doublons.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.schemas import CandidateProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PassageChunk:
    """Segment de texte rattaché à un `candidate_id`."""

    candidate_id: str
    chunk_index: int
    total_chunks: int
    text: str
    token_count: int


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalise chaque ligne d'une matrice 2D selon la norme L2 (float32)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return normalized.astype(np.float32, copy=False)


class E5EmbeddingEngine:
    """Interface réutilisable d'encodage multilingue E5 (dimension 768)."""

    def __init__(
        self,
        model_name: str = DEFAULT_CONFIG.embedding_model_name,
        *,
        expected_dim: int = DEFAULT_CONFIG.embedding_dim,
        query_prefix: str = DEFAULT_CONFIG.query_prefix,
        passage_prefix: str = DEFAULT_CONFIG.passage_prefix,
        batch_size: int = DEFAULT_CONFIG.batch_size,
        max_seq_length: int = DEFAULT_CONFIG.max_seq_length,
        device: str | None = None,
        local_files_only: bool = DEFAULT_CONFIG.local_files_only,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = int(expected_dim)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = int(batch_size)
        self.max_seq_length = int(max_seq_length)
        self.local_files_only = local_files_only
        self._requested_device = device
        self._model = None
        self._tokenizer = None
        self._device: str | None = None

    def _resolve_device(self) -> str:
        if self._requested_device:
            return self._requested_device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def load_model(self) -> None:
        """Charge le modèle `SentenceTransformer` une seule fois."""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        self._device = self._resolve_device()
        logger.info(
            "Chargement du modèle d'embeddings %s sur %s (local_files_only=%s)...",
            self.model_name,
            self._device,
            self.local_files_only,
        )
        try:
            model = SentenceTransformer(
                self.model_name,
                device=self._device,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            if not self.local_files_only:
                logger.warning(
                    "Tentative de chargement en ligne échouée (%s), essai depuis le cache local...",
                    exc,
                )
                model = SentenceTransformer(
                    self.model_name,
                    device=self._device,
                    local_files_only=True,
                )
            else:
                raise

        model.max_seq_length = self.max_seq_length
        self._model = model
        self._tokenizer = getattr(model, "tokenizer", None)

        get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        dim = get_dim() if callable(get_dim) else None
        if dim is not None and int(dim) != self.expected_dim:
            raise ValueError(
                f"Dimension d'embedding inattendue pour {self.model_name} : "
                f"{dim} (attendue : {self.expected_dim})."
            )
        logger.info("Modèle %s prêt (dimension=%d, device=%s).", self.model_name, self.expected_dim, self._device)

    @property
    def device(self) -> str:
        if self._device is None:
            return self._resolve_device()
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _validate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] > 0 and arr.shape[1] != self.expected_dim:
            raise ValueError(
                f"Dimension d'embeddings invalide : {arr.shape[1]} (attendue : {self.expected_dim})."
            )
        return l2_normalize(arr)

    def _prepare_prefixed(self, texts: Sequence[str], prefix: str) -> list[str]:
        prepared: list[str] = []
        for text in texts:
            clean = str(text or "").strip()
            if clean.startswith(prefix):
                prepared.append(clean)
            else:
                prepared.append(f"{prefix}{clean}")
        return prepared

    def _encode_raw(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.expected_dim), dtype=np.float32)
        self.load_model()
        assert self._model is not None
        embeddings = self._model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return self._validate_embeddings(embeddings)

    def encode_queries(
        self,
        queries: Sequence[str] | str,
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode une ou plusieurs requêtes avec le préfixe E5 `query: `."""
        if isinstance(queries, str):
            queries_list = [queries]
        else:
            queries_list = list(queries)
        prefixed = self._prepare_prefixed(queries_list, self.query_prefix)
        return self._encode_raw(prefixed, batch_size=batch_size, show_progress_bar=show_progress_bar)

    def encode_passages(
        self,
        passages: Sequence[str] | str,
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode un ou plusieurs passages/CV avec le préfixe E5 `passage: `."""
        if isinstance(passages, str):
            passages_list = [passages]
        else:
            passages_list = list(passages)
        prefixed = self._prepare_prefixed(passages_list, self.passage_prefix)
        return self._encode_raw(prefixed, batch_size=batch_size, show_progress_bar=show_progress_bar)

    def analyze_token_lengths(self, texts: Sequence[str]) -> dict[str, float]:
        """Analyse la longueur des textes en tokens avec le tokenizer E5."""
        self.load_model()
        tokenizer = self._tokenizer
        lengths: list[int] = []
        for text in texts:
            if tokenizer is not None:
                ids = tokenizer.encode(str(text or ""), add_special_tokens=False, truncation=False)
                lengths.append(len(ids))
            else:
                lengths.append(len(str(text or "").split()))

        if not lengths:
            return {"count": 0, "min": 0, "median": 0, "mean": 0, "p95": 0, "max": 0, "over_512": 0}

        arr = np.asarray(lengths, dtype=np.float32)
        return {
            "count": int(arr.size),
            "min": int(arr.min()),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "p95": float(np.percentile(arr, 95)),
            "max": int(arr.max()),
            "over_512": int((arr > 512).sum()),
            "pct_over_512": float((arr > 512).mean() * 100.0),
        }

    def chunk_text(
        self,
        text: str,
        *,
        candidate_id: str,
        max_tokens: int = DEFAULT_CONFIG.chunk_max_tokens,
        overlap_tokens: int = DEFAULT_CONFIG.chunk_overlap_tokens,
    ) -> list[PassageChunk]:
        """Découpe un CV long en segments avec chevauchement en tokens.

        Si le tokenizer est chargé, découpe directement sur les tokens E5 ;
        sinon fallback par mots afin de rester testable sans téléchargement.
        """
        clean = str(text or "").strip()
        if not clean:
            return [PassageChunk(candidate_id=candidate_id, chunk_index=0, total_chunks=1, text="", token_count=0)]

        if max_tokens <= 0:
            raise ValueError("max_tokens doit être strictement positif.")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens doit vérifier 0 <= overlap_tokens < max_tokens.")

        step = max_tokens - overlap_tokens
        tokenizer = self._tokenizer

        if tokenizer is not None:
            token_ids = tokenizer.encode(clean, add_special_tokens=False, truncation=False)
            if len(token_ids) <= max_tokens:
                return [
                    PassageChunk(
                        candidate_id=candidate_id,
                        chunk_index=0,
                        total_chunks=1,
                        text=clean,
                        token_count=len(token_ids),
                    )
                ]
            slices = [token_ids[i : i + max_tokens] for i in range(0, len(token_ids), step)]
            chunks: list[PassageChunk] = []
            for idx, ids in enumerate(slices):
                decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
                if decoded:
                    chunks.append(
                        PassageChunk(
                            candidate_id=candidate_id,
                            chunk_index=idx,
                            total_chunks=len(slices),
                            text=decoded,
                            token_count=len(ids),
                        )
                    )
                if idx * step + max_tokens >= len(token_ids):
                    break
            total = len(chunks)
            return [
                PassageChunk(
                    candidate_id=c.candidate_id,
                    chunk_index=i,
                    total_chunks=total,
                    text=c.text,
                    token_count=c.token_count,
                )
                for i, c in enumerate(chunks)
            ]

        # Fallback par mots (utile pour tests unitaires sans chargement modèle)
        words = clean.split()
        if len(words) <= max_tokens:
            return [
                PassageChunk(
                    candidate_id=candidate_id,
                    chunk_index=0,
                    total_chunks=1,
                    text=clean,
                    token_count=len(words),
                )
            ]
        chunks = []
        for start in range(0, len(words), step):
            seg = words[start : start + max_tokens]
            chunks.append(
                PassageChunk(
                    candidate_id=candidate_id,
                    chunk_index=len(chunks),
                    total_chunks=0,
                    text=" ".join(seg),
                    token_count=len(seg),
                )
            )
            if start + max_tokens >= len(words):
                break
        total = len(chunks)
        return [
            PassageChunk(
                candidate_id=c.candidate_id,
                chunk_index=i,
                total_chunks=total,
                text=c.text,
                token_count=c.token_count,
            )
            for i, c in enumerate(chunks)
        ]

    def build_candidate_chunks(
        self,
        candidates: Sequence[CandidateProfile],
        *,
        max_tokens: int = DEFAULT_CONFIG.chunk_max_tokens,
        overlap_tokens: int = DEFAULT_CONFIG.chunk_overlap_tokens,
    ) -> list[PassageChunk]:
        """Génère tous les segments avec mapping vers `candidate_id`."""
        all_chunks: list[PassageChunk] = []
        for cand in candidates:
            all_chunks.extend(
                self.chunk_text(
                    cand.resume_text,
                    candidate_id=cand.candidate_id,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                )
            )
        return all_chunks


# Singleton partagé pour éviter de recharger le modèle plusieurs fois par processus
_SHARED_ENGINE: E5EmbeddingEngine | None = None


def get_shared_embedding_engine(config: SearchConfig = DEFAULT_CONFIG) -> E5EmbeddingEngine:
    """Retourne l'instance partagée de `E5EmbeddingEngine` (réutilisable par Reda/Ayman)."""
    global _SHARED_ENGINE
    if _SHARED_ENGINE is None:
        _SHARED_ENGINE = E5EmbeddingEngine(
            model_name=config.embedding_model_name,
            expected_dim=config.embedding_dim,
            query_prefix=config.query_prefix,
            passage_prefix=config.passage_prefix,
            batch_size=config.batch_size,
            max_seq_length=config.max_seq_length,
            local_files_only=config.local_files_only,
        )
    return _SHARED_ENGINE
