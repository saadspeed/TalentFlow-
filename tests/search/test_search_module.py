"""Tests unitaires et d'intégration complets pour le Module 2 — Recherche NLP.

Couvre :
- Chargement CSV et fusion profils enrichis (module 3)
- Tokenisation préservant C++, C#, .NET, Node.js, React, Power BI, Docker, AWS
- Recherche lexicale BM25Okapi (k1/b, filtres catégorie, déterminisme)
- Moteur d'embeddings E5 (dimension 768, normalisation L2, préfixes, chunking)
- Index FAISS (IndexFlatIP, sauvegarde/rechargement, mapping, index obsolète)
- Fusion hybride pondérée et RRF (scores constants, division par zéro, négatifs, égalités)
- Filtres structurés (catégorie, compétences, expérience, formation, métier)
- Fonction obligatoire `search_candidates()` et Contrat C
- Router FastAPI `POST /api/search` via TestClient (application isolée)
- Métriques d'évaluation (Precision@K, Recall@K, MRR, NDCG@K, latences)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routers import search as search_router_module
from src.search.bm25_engine import BM25SearchEngine
from src.search.config import SearchConfig
from src.search.data_loader import load_candidates_from_csv, merge_enriched_profiles
from src.search.embedding_engine import E5EmbeddingEngine, l2_normalize
from src.search.evaluation import (
    evaluate_ranked_results,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)
from src.search.faiss_index import FAISSIndexManager
from src.search.filters import candidate_matches_filters, parse_filters
from src.search.fusion import fuse_results, fuse_rrf, fuse_weighted, normalize_score_map
from src.search.schemas import CandidateProfile, SearchFilters
from src.search.search_service import (
    CandidateSearchService,
    SearchIndexUnavailableError,
    search_candidates,
)
from src.search.text_processing import extract_known_skills, tokenize_cv


@pytest.fixture()
def sample_candidates() -> list[CandidateProfile]:
    return [
        CandidateProfile(
            candidate_id="cand_00001",
            category="INFORMATION_TECHNOLOGY",
            resume_text="Senior Python backend developer with SQL, FastAPI, PostgreSQL, Docker and AWS experience.",
            skills=["Python", "SQL", "FastAPI", "Docker"],
            years_experience=5.0,
            education=["Master Informatique"],
            job_titles=["Backend Developer"],
        ),
        CandidateProfile(
            candidate_id="cand_00002",
            category="DATA_SCIENCE",
            resume_text="Data Scientist specialized in Machine Learning, NLP, Python, scikit-learn and Power BI.",
            skills=["Python", "Machine Learning", "NLP"],
            years_experience=3.0,
            education=["Master Data Science"],
            job_titles=["Data Scientist"],
        ),
        CandidateProfile(
            candidate_id="cand_00003",
            category="INFORMATION_TECHNOLOGY",
            resume_text="Full stack engineer experienced in C++, C#, .NET, React and Node.js applications.",
        ),
        CandidateProfile(
            candidate_id="cand_00004",
            category="HR",
            resume_text="Human Resources Manager focused on recruitment, onboarding, structured interviews and HRIS.",
        ),
        CandidateProfile(
            candidate_id="cand_00005",
            category="FINANCE",
            resume_text="Financial analyst with GAAP accounting, budgeting, forecasting and Excel dashboards.",
        ),
    ]


def _make_fake_embeddings(n: int, dim: int = 768, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    return l2_normalize(mat)


def _make_isolated_service(
    sample_candidates: list[CandidateProfile],
    tmp_path: Path,
) -> CandidateSearchService:
    dim = 768
    # Embeddings déterministes alignés manuellement pour les tests sémantiques
    embs = np.zeros((len(sample_candidates), dim), dtype=np.float32)
    embs[0, 0] = 1.0  # Python/SQL backend
    embs[1, 0] = 0.7
    embs[1, 1] = 0.7  # Data Science
    embs[2, 2] = 1.0  # C++/C#/.NET/React/Node.js
    embs[3, 3] = 1.0  # HR
    embs[4, 4] = 1.0  # Finance
    embs = l2_normalize(embs)

    mapping = [
        {
            "vector_id": i,
            "candidate_id": c.candidate_id,
            "category": c.category,
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 20,
        }
        for i, c in enumerate(sample_candidates)
    ]

    faiss_mgr = FAISSIndexManager(dimension=dim)
    faiss_mgr.build(embs, mapping)
    faiss_mgr.save(tmp_path)

    fake_engine = MagicMock(spec=E5EmbeddingEngine)
    fake_engine.expected_dim = dim
    fake_engine.load_model.return_value = None

    def _encode_queries(queries, **kwargs):
        q_text = queries if isinstance(queries, str) else queries[0]
        vec = np.zeros((1, dim), dtype=np.float32)
        ql = q_text.lower()
        if "python" in ql or "sql" in ql or "backend" in ql:
            vec[0, 0] = 1.0
        elif "hr" in ql or "ressources humaines" in ql or "recrutement" in ql:
            vec[0, 3] = 1.0
        elif "finance" in ql or "comptable" in ql:
            vec[0, 4] = 1.0
        else:
            vec[0, 2] = 1.0
        return l2_normalize(vec)

    fake_engine.encode_queries.side_effect = _encode_queries

    return CandidateSearchService(
        candidates=sample_candidates,
        embedding_engine=fake_engine,
        faiss_manager=faiss_mgr,
        auto_load_faiss=False,
    )


# ---------------------------------------------------------------------------
# 1. Données & Tokenisation
# ---------------------------------------------------------------------------


def test_load_candidates_from_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "resumes.csv"
    csv_file.write_text(
        "candidate_id,source_id,source_dataset,resume_text,category\n"
        "cand_00001,1,Resume.csv,Python SQL developer,information-technology\n"
        "cand_00001,1,Resume.csv,Duplicate ID skipped,hr\n"
        "cand_00002,2,Resume.csv,HR recruitment manager,HR\n",
        encoding="utf-8",
    )
    loaded = load_candidates_from_csv(csv_file)
    assert len(loaded) == 2
    assert loaded[0].candidate_id == "cand_00001"
    assert loaded[0].category == "INFORMATION_TECHNOLOGY"
    assert loaded[1].category == "HR"


def test_merge_enriched_profiles_preserves_missing(sample_candidates: list[CandidateProfile]) -> None:
    enriched = {
        "cand_00003": {
            "skills": ["C++", "React"],
            "years_experience": 6,
            "education": ["Ingénieur"],
            "job_titles": ["Lead Engineer"],
        }
    }
    merged = merge_enriched_profiles(sample_candidates, enriched)
    c3 = next(c for c in merged if c.candidate_id == "cand_00003")
    c4 = next(c for c in merged if c.candidate_id == "cand_00004")
    assert c3.skills == ["C++", "React"]
    assert c3.years_experience == 6.0
    assert c4.skills == []
    assert c4.years_experience is None


def test_tokenize_cv_preserves_tech_tokens() -> None:
    text = "Experience with Python, SQL, C++, C#, .NET, Node.js, React, Power BI, Machine Learning, Docker & AWS."
    tokens = tokenize_cv(text)
    for expected in ("python", "sql", "c++", "c#", ".net", "node.js", "react", "docker", "aws"):
        assert expected in tokens
    assert "power_bi" in tokens
    assert "machine_learning" in tokens


def test_extract_known_skills() -> None:
    skills = extract_known_skills("Développeur Python maîtrisant C++, .NET, Power BI, Docker et AWS.")
    for expected in ("Python", "C++", ".NET", "Power BI", "Docker", "AWS"):
        assert expected in skills


# ---------------------------------------------------------------------------
# 2. BM25
# ---------------------------------------------------------------------------


def test_bm25_ranking_and_category_filter(sample_candidates: list[CandidateProfile]) -> None:
    engine = BM25SearchEngine(sample_candidates, k1=1.5, b=0.75)
    hits = engine.search("Python SQL FastAPI backend", top_k=3)
    # Seuls 2 candidats du fixture contiennent réellement au moins un terme de la requête
    assert len(hits) == 2
    assert hits[0][0] == "cand_00001"
    assert hits[1][0] == "cand_00002"

    hr_hits = engine.search("recruitment HRIS", top_k=5, category="HR")
    assert len(hr_hits) == 1
    assert hr_hits[0][0] == "cand_00004"

    assert engine.search("", top_k=5) == []


# ---------------------------------------------------------------------------
# 3. Embeddings E5 & Chunking
# ---------------------------------------------------------------------------


def test_l2_normalize_unit_vectors() -> None:
    raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], 0.0)

    # Rejet explicite de NaN et Inf
    with pytest.raises(ValueError):
        l2_normalize(np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        l2_normalize(np.array([[np.inf, 1.0]], dtype=np.float32))


def test_shared_embedding_engine_singleton_by_config() -> None:
    from src.search.embedding_engine import get_shared_embedding_engine

    c1 = SearchConfig(max_seq_length=256)
    c2 = SearchConfig(max_seq_length=256)
    c3 = SearchConfig(max_seq_length=512)
    assert get_shared_embedding_engine(c1) is get_shared_embedding_engine(c2)
    assert get_shared_embedding_engine(c1) is not get_shared_embedding_engine(c3)


def test_e5_prefixes_and_dimension_validation() -> None:
    engine = E5EmbeddingEngine(expected_dim=768)
    assert engine._prepare_prefixed(["Python developer"], "query: ") == ["query: Python developer"]
    assert engine._prepare_prefixed(["query: already"], "query: ") == ["query: already"]
    assert engine._prepare_prefixed(["CV text"], "passage: ") == ["passage: CV text"]

    with pytest.raises(ValueError):
        engine._validate_embeddings(np.ones((2, 384), dtype=np.float32))

    valid = engine._validate_embeddings(np.ones((2, 768), dtype=np.float32))
    assert valid.shape == (2, 768)
    assert valid.dtype == np.float32
    assert np.allclose(np.linalg.norm(valid, axis=1), 1.0, atol=1e-5)


def test_chunk_long_resume_with_overlap() -> None:
    engine = E5EmbeddingEngine(expected_dim=768)
    long_text = " ".join(f"word{i}" for i in range(1000))
    chunks = engine.chunk_text(long_text, candidate_id="cand_99", max_tokens=400, overlap_tokens=50)
    assert len(chunks) == 3
    assert all(c.candidate_id == "cand_99" for c in chunks)
    assert all(c.total_chunks == 3 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


# ---------------------------------------------------------------------------
# 4. FAISS Index
# ---------------------------------------------------------------------------


def test_faiss_build_save_reload_and_deduplication(tmp_path: Path) -> None:
    dim = 768
    embs = _make_fake_embeddings(4, dim=dim, seed=7)
    # 2 segments pour cand_A afin de tester la déduplication MAX
    mapping = [
        {"vector_id": 0, "candidate_id": "cand_A", "category": "IT", "chunk_index": 0, "total_chunks": 2, "token_count": 100},
        {"vector_id": 1, "candidate_id": "cand_A", "category": "IT", "chunk_index": 1, "total_chunks": 2, "token_count": 100},
        {"vector_id": 2, "candidate_id": "cand_B", "category": "HR", "chunk_index": 0, "total_chunks": 1, "token_count": 80},
        {"vector_id": 3, "candidate_id": "cand_C", "category": "IT", "chunk_index": 0, "total_chunks": 1, "token_count": 90},
    ]

    mgr = FAISSIndexManager(dimension=dim)
    mgr.build(embs, mapping, metadata={"corpus_sha256": "abc123"})
    mgr.save(tmp_path)

    reloaded = FAISSIndexManager(dimension=dim)
    reloaded.load(tmp_path, load_embeddings=True)
    assert reloaded.index is not None and reloaded.index.ntotal == 4
    assert reloaded.embeddings is not None and reloaded.embeddings.shape == (4, dim)

    hits = reloaded.search(embs[1], top_k=3)
    ids = [cid for cid, _ in hits]
    assert len(ids) == len(set(ids))  # Aucun doublon
    assert ids[0] == "cand_A"

    # Filtre catégorie
    hr_hits = reloaded.search(embs[1], top_k=3, category="HR")
    assert [cid for cid, _ in hr_hits] == ["cand_B"]

    # Détection d'index obsolète
    stale, reasons = reloaded.is_stale(expected_corpus_sha256="different_hash")
    assert stale is True
    assert len(reasons) >= 1
    fresh, reasons_fresh = reloaded.is_stale(expected_corpus_sha256="abc123", expected_num_candidates=3)
    assert fresh is False
    assert reasons_fresh == []


# ---------------------------------------------------------------------------
# 5. Fusion hybride & Edge cases
# ---------------------------------------------------------------------------


def test_normalize_score_map_edge_cases() -> None:
    assert normalize_score_map({}) == {}
    assert normalize_score_map({"a": 5.0, "b": 5.0}) == {"a": 1.0, "b": 1.0}
    assert normalize_score_map({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}
    neg = normalize_score_map({"a": -2.0, "b": 2.0})
    assert np.isclose(neg["a"], 0.0)
    assert np.isclose(neg["b"], 1.0)
    nan_case = normalize_score_map({"a": float("nan"), "b": 1.0})
    assert np.isclose(nan_case["a"], 0.0)
    assert np.isclose(nan_case["b"], 1.0)


def test_weighted_and_rrf_fusion_deterministic() -> None:
    bm25 = [("cand_1", 10.0), ("cand_2", 5.0), ("cand_1", 12.0)]  # doublon cand_1
    sem = [("cand_2", 0.9), ("cand_3", 0.6)]

    w = fuse_weighted(bm25, sem, alpha=0.5, top_k=3)
    assert len(w) == 3
    assert len({item.candidate_id for item in w}) == 3
    # cand_2 est fort dans les deux listes
    assert w[0].candidate_id == "cand_2"

    r = fuse_rrf(bm25, sem, alpha=0.6, rrf_k=60, top_k=3)
    assert len(r) == 3
    assert len({item.candidate_id for item in r}) == 3

    with pytest.raises(ValueError):
        fuse_results(bm25, sem, method="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. Filtres structurés
# ---------------------------------------------------------------------------


def test_structured_filters(sample_candidates: list[CandidateProfile]) -> None:
    f = parse_filters({"category": "INFORMATION_TECHNOLOGY", "min_years_experience": 4, "skills": ["Python"]})
    assert candidate_matches_filters(sample_candidates[0], f) is True
    assert candidate_matches_filters(sample_candidates[1], f) is False
    # cand_00003 n'a pas years_experience -> rejeté sans inventer la donnée
    assert candidate_matches_filters(sample_candidates[2], f) is False


# ---------------------------------------------------------------------------
# 7. Service & Contrat C & FastAPI Router
# ---------------------------------------------------------------------------


def test_service_and_contract_c(sample_candidates: list[CandidateProfile], tmp_path: Path) -> None:
    service = _make_isolated_service(sample_candidates, tmp_path)

    resp = service.search_contract_c("Développeur Python SQL backend", top_k=3)
    assert set(resp.keys()) == {"query", "results"}
    assert resp["query"] == "Développeur Python SQL backend"
    assert len(resp["results"]) == 3
    for item in resp["results"]:
        assert set(item.keys()) == {"candidate_id", "score"}
        assert isinstance(item["candidate_id"], str)
        assert isinstance(item["score"], float)
    assert resp["results"][0]["candidate_id"] == "cand_00001"

    # Requête vide
    empty = service.search_contract_c("   ", top_k=5)
    assert empty == {"query": "", "results": []}

    # Filtre catégorie sans résultat
    none_res = service.search_detailed("Python", filters={"category": "AVIATION"}, top_k=5)
    assert none_res.total == 0
    assert none_res.results == []


def test_fastapi_router_endpoints(sample_candidates: list[CandidateProfile], tmp_path: Path, monkeypatch) -> None:
    app = FastAPI()
    app.include_router(search_router_module.router)
    client = TestClient(app)

    service = _make_isolated_service(sample_candidates, tmp_path)
    monkeypatch.setattr(search_router_module, "_get_service", lambda: service)

    r = client.post(
        "/api/search",
        json={"query": "Développeur Python avec SQL", "category": "INFORMATION_TECHNOLOGY", "limit": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "Développeur Python avec SQL"
    assert body["total"] >= 1
    assert "relevance_score" in body["results"][0]
    assert "explanation" in body["results"][0]
    assert "matched_skills" in body["results"][0]
    assert body["results"][0]["category"] == "INFORMATION_TECHNOLOGY"

    # Requête vide -> 422
    r_empty = client.post("/api/search", json={"query": "   ", "limit": 5})
    assert r_empty.status_code == 422

    # Limite invalide -> 422
    r_limit = client.post("/api/search", json={"query": "Python", "limit": 0})
    assert r_limit.status_code == 422

    # Index indisponible -> 503
    broken_service = MagicMock()
    broken_service.search_detailed.side_effect = SearchIndexUnavailableError("Index absent")
    monkeypatch.setattr(search_router_module, "_get_service", lambda: broken_service)
    r_503 = client.post("/api/search", json={"query": "Python", "limit": 5})
    assert r_503.status_code == 503


# ---------------------------------------------------------------------------
# 8. Métriques d'évaluation
# ---------------------------------------------------------------------------


def test_evaluation_metrics() -> None:
    ranked = ["c1", "c2", "c3", "c4", "c5"]
    rel = {"c1", "c3", "c6"}
    assert np.isclose(precision_at_k(ranked, rel, 5), 2 / 5)
    assert np.isclose(recall_at_k(ranked, rel, 5), 2 / 3)
    assert np.isclose(reciprocal_rank(ranked, rel), 1.0)
    assert np.isclose(reciprocal_rank(["x", "c3"], rel), 0.5)
    assert 0.0 < ndcg_at_k(ranked, {"c1": 2.0, "c3": 1.0}, 5) <= 1.0

    summary = evaluate_ranked_results(
        [ranked],
        [{"c1": 2.0, "c3": 1.0, "c6": 1.0}],
        method="hybrid",
        latencies_ms=[10.0, 20.0, 30.0],
    )
    assert summary.num_queries == 1
    assert np.isclose(summary.recall_at_5, 2 / 3)
    lat = summarize_latencies([10.0, 20.0, 30.0])
    assert np.isclose(lat["median_ms"], 20.0)


# ---------------------------------------------------------------------------
# 9. Smoke test sur le vrai corpus nettoyé (si présent localement)
# ---------------------------------------------------------------------------


def test_real_corpus_bm25_smoke() -> None:
    csv_path = SearchConfig().resumes_csv_path
    if not csv_path.exists():
        pytest.skip("resumes_clean.csv absent en local")
    candidates = load_candidates_from_csv(csv_path)
    assert len(candidates) >= 100
    engine = BM25SearchEngine(candidates)
    hits = engine.search("Python SQL Docker AWS", top_k=5)
    assert len(hits) == 5
    assert len({cid for cid, _ in hits}) == 5


# ---------------------------------------------------------------------------
# 10. Tests de non-régression de l'audit indépendant (défauts 1 à 8)
# ---------------------------------------------------------------------------


def test_regression_dataset_fingerprint_detects_content_change() -> None:
    from src.search.data_loader import dataset_fingerprint

    c1 = [CandidateProfile(candidate_id="c1", category="IT", resume_text="Python SQL")]
    c2 = [CandidateProfile(candidate_id="c1", category="IT", resume_text="Golang GCP")]  # même longueur !
    c3 = [CandidateProfile(candidate_id="c1", category="HR", resume_text="Python SQL")]  # catégorie changée
    c4 = [CandidateProfile(candidate_id="c1", category="IT", resume_text="Python SQL", skills=["Python"])]

    f1 = dataset_fingerprint(c1)["corpus_sha256"]
    f2 = dataset_fingerprint(c2)["corpus_sha256"]
    f3 = dataset_fingerprint(c3)["corpus_sha256"]
    f4 = dataset_fingerprint(c4)["corpus_sha256"]

    assert f1 != f2
    assert f1 != f3
    assert f1 != f4


def test_regression_skill_filters_no_false_positives() -> None:
    js_cand = CandidateProfile(
        candidate_id="js1",
        category="INFORMATION_TECHNOLOGY",
        resume_text="Frontend engineer with JavaScript, React and TypeScript.",
    )
    acc_cand = CandidateProfile(
        candidate_id="ac1",
        category="ACCOUNTANT",
        resume_text="Senior Accounting manager specializing in GAAP audit.",
    )
    cpp_cand = CandidateProfile(
        candidate_id="cpp1",
        category="ENGINEERING",
        resume_text="Embedded engineer using C++, C# and .NET.",
    )

    # Java ne doit PAS matcher JavaScript
    assert candidate_matches_filters(js_cand, parse_filters({"skills": ["Java"]})) is False
    # C ne doit PAS matcher Accounting ni C++ / C#
    assert candidate_matches_filters(acc_cand, parse_filters({"skills": ["C"]})) is False
    assert candidate_matches_filters(cpp_cand, parse_filters({"skills": ["C"]})) is False
    # C++, C# et .NET doivent être préservés exactement
    assert candidate_matches_filters(cpp_cand, parse_filters({"skills": ["C++", "C#", ".NET"]})) is True


def test_regression_matched_skills_no_padding_and_negation() -> None:
    from src.search.explanation import build_match_explanation

    cand = CandidateProfile(
        candidate_id="c_neg",
        category="INFORMATION_TECHNOLOGY",
        resume_text=(
            "Developer experienced with Python and SQL. "
            "No experience with Kubernetes. "
            "Planning to learn Rust and currently learning Go. "
            "Also knows Docker and AWS."
        ),
    )
    _, _, matched = build_match_explanation(
        "Python Kubernetes Rust Go",
        cand,
        mode="hybrid",
    )
    # Seul Python est demandé ET attesté (pas Docker/AWS en remplissage, pas Kubernetes nié, pas Rust/Go prévus)
    assert matched == ["Python"]


def test_regression_alpha_harmonized_across_config_and_fusion() -> None:
    from src.search.config import DEFAULT_CONFIG
    from src.search.schemas import DetailedSearchResponse

    assert DEFAULT_CONFIG.default_alpha == 0.85
    assert DetailedSearchResponse(query="test").alpha == 0.85


def test_regression_faiss_multichunk_progressive_topk() -> None:
    dim = 768
    rng = np.random.default_rng(123)
    # 120 segments appartenant au même candidat c_big, puis 5 candidats distincts
    n_big = 120
    embs = l2_normalize(rng.standard_normal((n_big + 5, dim)).astype(np.float32))
    q = embs[0:1]
    # Rendre les 120 premiers segments quasi-identiques à la requête
    for i in range(n_big):
        embs[i] = l2_normalize(q[0] + 0.001 * embs[i])[0]
    mapping = [
        {"vector_id": i, "candidate_id": "c_big", "category": "IT", "chunk_index": i, "total_chunks": n_big}
        for i in range(n_big)
    ] + [
        {"vector_id": n_big + j, "candidate_id": f"c_{j}", "category": "IT", "chunk_index": 0, "total_chunks": 1}
        for j in range(5)
    ]

    mgr = FAISSIndexManager(dimension=dim)
    mgr.build(embs, mapping)
    hits = mgr.search(q, top_k=4)
    ids = [cid for cid, _ in hits]
    assert len(ids) == 4
    assert len(set(ids)) == 4


def test_regression_faiss_strict_load_rejects_bad_metadata(tmp_path: Path) -> None:
    dim = 768
    embs = _make_fake_embeddings(2, dim=dim, seed=1)
    mapping = [
        {"vector_id": 0, "candidate_id": "c1", "category": "IT"},
        {"vector_id": 1, "candidate_id": "c2", "category": "HR"},
    ]
    mgr = FAISSIndexManager(dimension=dim)
    mgr.build(embs, mapping, metadata={"corpus_sha256": "hash_v1"})
    mgr.save(tmp_path)

    reloaded = FAISSIndexManager(dimension=dim)
    with pytest.raises(ValueError):
        reloaded.load(tmp_path, expected_corpus_sha256="hash_v2", strict=True)
    with pytest.raises(ValueError):
        reloaded.load(tmp_path, expected_model_name="other/model", strict=True)


def test_regression_bm25_no_match_returns_empty(sample_candidates: list[CandidateProfile]) -> None:
    engine = BM25SearchEngine(sample_candidates)
    hits = engine.search("xyzzynonexistentterm999", top_k=5)
    assert hits == []


# ---------------------------------------------------------------------------
# 11. Tests du protocole d'évaluation scientifique
# ---------------------------------------------------------------------------


def test_protocol_rejects_ai_and_unknown_provenance(tmp_path: Path) -> None:
    from scripts.search.score_human_annotations import load_human_annotations

    bad_ai = tmp_path / "ai.csv"
    bad_ai.write_text(
        "query_id,query,candidate_id,relevance,justification,annotation_source\n"
        "Q01,Python,c1,2,auto,ai_assisted_rule_based\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Provenance non humaine"):
        load_human_annotations(bad_ai, strict_provenance=True)

    bad_unk = tmp_path / "unk.csv"
    bad_unk.write_text(
        "query_id,query,candidate_id,relevance,justification,annotation_source\n"
        "Q01,Python,c1,1,,unknown_source\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Provenance non humaine"):
        load_human_annotations(bad_unk, strict_provenance=True)


def test_protocol_detects_duplicates_and_incomplete_queries(tmp_path: Path) -> None:
    from scripts.search.score_human_annotations import load_human_annotations

    dup = tmp_path / "dup.csv"
    dup.write_text(
        "query_id,query,candidate_id,relevance,justification,annotation_source\n"
        "Q01,Python,c1,2,,human_bilal\n"
        "Q01,Python,c1,1,,human_bilal\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Doublon"):
        load_human_annotations(dup)

    inc = tmp_path / "inc.csv"
    inc.write_text(
        "query_id,query,candidate_id,relevance,justification,annotation_source\n"
        "Q01,Python,c1,2,,human_bilal\n"
        "Q01,Python,c2,,,pending_human_annotation\n",
        encoding="utf-8",
    )
    _, _, audit = load_human_annotations(inc)
    assert audit["labeled_rows"] == 1
    assert audit["num_queries_complete"] == 0
    assert audit["incomplete_queries"]["Q01"] == {"annotated": 1, "expected": 2}


def test_protocol_blind_audit_locks_reveal_until_complete(tmp_path: Path) -> None:
    from scripts.search.audit_app import create_audit_app

    sample_csv = tmp_path / "sample.csv"
    sample_csv.write_text(
        "query_id,language,query,candidate_id,category,ai_relevance,ai_justification,human_relevance,human_justification,annotation_source\n"
        "Q01,fr,Python,cand_00001,IT,2,ok,,,pending_human_audit\n"
        "Q02,en,Data Science,cand_00002,DS,1,ok,1,,human_bilal\n",
        encoding="utf-8",
    )
    resumes_csv = tmp_path / "resumes.csv"
    resumes_csv.write_text(
        "candidate_id,source_id,source_dataset,resume_text,category\n"
        "cand_00001,1,t,Python backend developer,IT\n"
        "cand_00002,2,t,Data Science NLP,DS\n",
        encoding="utf-8",
    )
    app = create_audit_app(sample_csv=sample_csv, resumes_csv=resumes_csv)
    client = TestClient(app)

    # 1/2 annotée -> doit refuser de révéler (409 Conflict)
    r_locked = client.post("/api/agreement")
    assert r_locked.status_code == 409

    # Finaliser la 2e paire -> révélation autorisée (200)
    assert client.post("/api/annotate", json={"index": 0, "human_relevance": 2, "annotator": "human_bilal"}).status_code == 200
    r_open = client.post("/api/agreement")
    assert r_open.status_code == 200
    assert r_open.json()["exact_agreement_rate"] == 1.0


def test_protocol_bilingual_excerpt_extraction() -> None:
    from scripts.search.annotate_app import _extract_relevant_excerpts

    en_cv = " ".join(["General profile header."] * 40 + ["Extensive experience in corporate legal compliance and contract law drafting."])
    excerpts = _extract_relevant_excerpts(
        "Avocat droit des contrats conformité juridique",
        en_cv,
        query_id="Q20",
    )
    joined = " ".join(excerpts).lower()
    assert "legal" in joined or "compliance" in joined or "contract" in joined


def test_regression_postgres_loader_includes_source_id(monkeypatch) -> None:
    """Vérifie que `load_candidates_from_postgres` lit `source_id` pour garantir un SHA-256 identique au CSV."""
    import sys
    import types
    from src.search.data_loader import dataset_fingerprint, load_candidates_from_postgres

    executed_sql: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql):
            executed_sql.append(sql)

        def fetchall(self):
            return [
                {
                    "candidate_id": "cand_00001",
                    "source_id": "12345",
                    "source_dataset": "Resume.csv",
                    "category": "INFORMATION_TECHNOLOGY",
                    "resume_text": "Python SQL developer",
                }
            ]

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

    fake_db = types.ModuleType("backend.database")
    fake_db.get_connection = lambda: _FakeConn()
    monkeypatch.setitem(sys.modules, "backend.database", fake_db)

    pg_cands = load_candidates_from_postgres()
    assert "source_id" in executed_sql[0]
    assert pg_cands[0].source_id == "12345"

    csv_equiv = [
        CandidateProfile(
            candidate_id="cand_00001",
            source_id="12345",
            source_dataset="Resume.csv",
            category="INFORMATION_TECHNOLOGY",
            resume_text="Python SQL developer",
        )
    ]
    assert dataset_fingerprint(pg_cands)["corpus_sha256"] == dataset_fingerprint(csv_equiv)["corpus_sha256"]
