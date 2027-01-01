"""Unit tests for persistent atomic E5 embedding cache (Module 4/5)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from src.matching.embedding_adapter import C2E5EmbeddingProvider
from src.matching.embedding_cache import (
    CACHE_SCHEMA_VERSION,
    CacheSignature,
    PersistentEmbeddingCache,
)
from src.matching.schemas import CandidateProfile, JobOfferProfile


class _CountingFakeE5:
    """Deterministic encoder tracking exact passage encode calls."""

    def __init__(
        self,
        *,
        model_name: str = "intfloat/multilingual-e5-base",
        model_revision: str = "rev-abc",
        expected_dim: int = 4,
        max_seq_length: int = 512,
        passage_prefix: str = "passage: ",
    ) -> None:
        self.model_name = model_name
        self.model_revision = model_revision
        self.expected_dim = expected_dim
        self.max_seq_length = max_seq_length
        self.passage_prefix = passage_prefix
        self.encoded_passages_history: list[list[str]] = []
        self.encoded_queries_history: list[list[str]] = []

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        self.encoded_queries_history.append(list(queries))
        return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(queries), 1))

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        self.encoded_passages_history.append(list(passages))
        out = []
        for idx, p in enumerate(passages):
            base = float(len(p) % 10 + 1)
            vec = np.array([base, 0.5, float(idx + 1) * 0.1, 0.2], dtype=np.float32)
            vec = vec / np.linalg.norm(vec)
            out.append(vec)
        return np.vstack(out).astype(np.float32)


def test_persistent_cache_survives_restart_with_zero_reencoding(tmp_path: Path) -> None:
    cands = [
        CandidateProfile(candidate_id="c1", skills=["Python"], summary="Backend dev"),
        CandidateProfile(candidate_id="c2", skills=["SQL"], summary="Data analyst"),
    ]
    job = JobOfferProfile(job_id="j1", job_title="Python Dev", required_skills=["Python"])

    # Cold process instance #1
    eng1 = _CountingFakeE5()
    prov1 = C2E5EmbeddingProvider(engine=eng1, persist_dir=tmp_path)
    res1 = prov1.compute_batch_similarity(cands, job)
    assert len(eng1.encoded_passages_history) == 1
    assert len(eng1.encoded_passages_history[0]) == 2
    assert prov1.cache_stats()["disk_entries"] == 2
    assert (tmp_path / "candidate_embeddings.npy").exists()
    assert (tmp_path / "candidate_embeddings_meta.json").exists()

    # Simulated restart: brand new provider & empty RAM cache reading same disk dir
    eng2 = _CountingFakeE5()
    prov2 = C2E5EmbeddingProvider(engine=eng2, persist_dir=tmp_path)
    res2 = prov2.compute_batch_similarity(cands, job)
    assert eng2.encoded_passages_history == []  # ZERO passage re-encoding!
    assert prov2.cache_stats()["disk_hits"] == 2
    assert prov2.cache_stats()["disk_reencoded"] == 0
    assert res2[0].semantic_cosine_raw == res1[0].semantic_cosine_raw
    assert res2[1].semantic_cosine_raw == res1[1].semantic_cosine_raw


def test_persistent_cache_reencodes_only_modified_or_added_candidates(tmp_path: Path) -> None:
    c1 = CandidateProfile(candidate_id="c1", skills=["Python"], summary="v1")
    c2 = CandidateProfile(candidate_id="c2", skills=["SQL"], summary="v1")
    job = JobOfferProfile(job_id="j1", job_title="Dev")

    eng1 = _CountingFakeE5()
    prov1 = C2E5EmbeddingProvider(engine=eng1, persist_dir=tmp_path)
    prov1.compute_batch_similarity([c1, c2], job)

    # Restart with c1 modified, c2 unchanged, c3 added
    c1_mod = CandidateProfile(candidate_id="c1", skills=["Python", "FastAPI"], summary="v2")
    c3_new = CandidateProfile(candidate_id="c3", skills=["Docker"], summary="new")
    eng2 = _CountingFakeE5()
    prov2 = C2E5EmbeddingProvider(engine=eng2, persist_dir=tmp_path)
    prov2.compute_batch_similarity([c1_mod, c2, c3_new], job)

    assert len(eng2.encoded_passages_history) == 1
    assert len(eng2.encoded_passages_history[0]) == 2  # ONLY c1_mod and c3_new!
    stats = prov2.cache_stats()
    assert stats["disk_hits"] == 1  # c2 reused from disk
    assert stats["disk_reencoded"] == 2
    assert stats["disk_updates"] == 1  # c1 updated in place
    assert stats["disk_entries"] == 3


def test_persistent_cache_prune_removed_candidates(tmp_path: Path) -> None:
    cands = [
        CandidateProfile(candidate_id="c1", summary="one"),
        CandidateProfile(candidate_id="c2", summary="two"),
        CandidateProfile(candidate_id="c3", summary="three"),
    ]
    eng = _CountingFakeE5()
    prov = C2E5EmbeddingProvider(engine=eng, persist_dir=tmp_path)
    prov.compute_batch_similarity(cands, JobOfferProfile(job_id="j1", job_title="Dev"))
    assert prov.cache_stats()["disk_entries"] == 3

    pruned = prov.prune_persistent_cache({"c1", "c3"})
    assert pruned == 1
    assert prov.cache_stats()["disk_entries"] == 2

    # Reload in fresh provider to confirm compaction persisted
    eng2 = _CountingFakeE5()
    prov2 = C2E5EmbeddingProvider(engine=eng2, persist_dir=tmp_path)
    prov2.compute_batch_similarity([cands[0], cands[2]], JobOfferProfile(job_id="j1", job_title="Dev"))
    assert eng2.encoded_passages_history == []
    assert prov2.cache_stats()["disk_entries"] == 2


def test_persistent_cache_invalidates_on_revision_or_model_change(tmp_path: Path) -> None:
    c1 = CandidateProfile(candidate_id="c1", summary="hello world")
    job = JobOfferProfile(job_id="j1", job_title="Dev")

    eng_old = _CountingFakeE5(model_revision="rev-1")
    prov_old = C2E5EmbeddingProvider(engine=eng_old, persist_dir=tmp_path)
    prov_old.compute_batch_similarity([c1], job)

    # New revision -> must invalidate and re-encode
    eng_new = _CountingFakeE5(model_revision="rev-2")
    prov_new = C2E5EmbeddingProvider(engine=eng_new, persist_dir=tmp_path)
    prov_new.compute_batch_similarity([c1], job)
    assert len(eng_new.encoded_passages_history) == 1
    assert len(eng_new.encoded_passages_history[0]) == 1
    meta = json.loads((tmp_path / "candidate_embeddings_meta.json").read_text(encoding="utf-8"))
    assert meta["signature"]["model_revision"] == "rev-2"


def test_persistent_cache_recovers_from_corrupt_or_nan_files(tmp_path: Path) -> None:
    sig = CacheSignature(
        schema_version=CACHE_SCHEMA_VERSION,
        model_name="m",
        model_revision="r",
        max_seq_length=512,
        passage_prefix="passage: ",
        embedding_dim=4,
    )
    cache = PersistentEmbeddingCache(tmp_path)
    # Write corrupt JSON
    (tmp_path / "candidate_embeddings.npy").write_bytes(b"bad")
    (tmp_path / "candidate_embeddings_meta.json").write_text("{corrupt", encoding="utf-8")
    assert cache.ensure_loaded(sig) == 0

    # Write NaN vector matrix
    nan_vec = np.array([[float("nan"), 0.0, 0.0, 1.0]], dtype=np.float32)
    with open(tmp_path / "candidate_embeddings.npy", "wb") as f:
        np.save(f, nan_vec, allow_pickle=False)
    (tmp_path / "candidate_embeddings_meta.json").write_text(
        json.dumps(
            {
                "signature": sig.as_dict(),
                "entries": {"c1": {"row": 0, "text_hash": "h", "source": "test"}},
            }
        ),
        encoding="utf-8",
    )
    cache2 = PersistentEmbeddingCache(tmp_path)
    assert cache2.ensure_loaded(sig) == 0

    with pytest.raises(ValueError):
        cache2.upsert_many(sig, [("c1", "h", nan_vec[0], "test")])


def test_persistent_cache_thread_safety(tmp_path: Path) -> None:
    sig = CacheSignature(
        schema_version=CACHE_SCHEMA_VERSION,
        model_name="m",
        model_revision="r",
        max_seq_length=512,
        passage_prefix="passage: ",
        embedding_dim=4,
    )
    cache = PersistentEmbeddingCache(tmp_path)
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for i in range(10):
                cid = f"w{worker_id}_c{i}"
                vec = np.array([1.0, float(worker_id), float(i), 0.5], dtype=np.float32)
                cache.upsert_many(sig, [(cid, f"hash_{cid}", vec, "thread_test")])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    reloaded = PersistentEmbeddingCache(tmp_path)
    assert reloaded.ensure_loaded(sig) == 40
