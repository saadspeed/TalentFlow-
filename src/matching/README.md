# Module 4 — Candidate-Job Matching (`src/matching`)

Implements the TalentFlow AI candidate–job matching engine owned by **Team Member 4**, integrated with:
- **C2 (Bilal):** shared `intfloat/multilingual-e5-base` engine (`src.search.get_shared_embedding_engine()`, dim `768`, `max_seq_length=512`, L2-normalized `float32`, revision `d128750597153bb5987e10b1c3493a34e5a4502a`).
- **C3 (Yassir):** enriched candidate profiles (`data/processed/resumes/candidates_enriched.json`, `c3-rules-5+f7303d1580a2`).
- **ESCO taxonomy:** read-only PostgreSQL tables (`skills`, `skill_taxonomy`, `occupation_skills`) with processed CSV fallback for offline tests.

## Public Interface

```python
from src.matching import match_candidate

result = match_candidate(candidate, job)
```

Accepts Pydantic models (`CandidateProfile`, `JobOfferProfile`) or plain `dict` payloads (C3 JSON, PostgreSQL rows, synthetic Parquet rows, or external JSON).

## Project Structure

| File | Responsibility |
|---|---|
| `schemas.py` | Internal Pydantic models (`CandidateProfile`, `C3SkillDetail`, `JobOfferProfile`, `MatchResult`, `ScoringWeights`, `MatchingConfig`). |
| `adapters.py` | Adapters for C3 `candidates_enriched.json` (cached by `mtime_ns` + `size`), PostgreSQL rows, synthetic Parquet rows, and external payloads. |
| `esco_repository.py` | Read-only ESCO index with precomputed `_norm_groups_by_id` (`frozenset`) for O(1) related-skill lookups. |
| `skills_matcher.py` | Authoritative C3 `skill_details` matching (ESCO ID + normalized name), two-pass deduplication, cached C3 bundles, and `missing_skills` vs `to_verify_skills` separation. |
| `experience_matcher.py` | Years-of-experience & seniority compatibility (`None` = unknown, NOT `0`; `experience_is_estimated` flagged; `internships` excluded). |
| `mandatory_matcher.py` | Mandatory vs optional requirement tracking, hard-rule separation, and `to_verify_requirements` safety. |
| `embedding_adapter.py` | `C2E5EmbeddingProvider` (reuses `get_shared_embedding_engine()`), vectorized batch cosine, `TeamMember2EmbeddingAdapter`, `NullEmbeddingProvider`, and non-semantic `TfIdfLexicalFallbackProvider`. |
| `embedding_cache.py` | `PersistentEmbeddingCache` — thread-safe atomic `.npy` + metadata JSON store with SHA-256 content invalidation and model/revision/dimension signature checks. |
| `scoring.py` | Configurable provisional weighted scoring (`provisional-v1`) with transparent weight renormalization and explanation builder. |
| `engine.py` | `MatchingEngine` orchestrator (`prepare_job`, `match`, `match_batch`) and public `match_candidate(candidate, job)`. |
| `evaluation.py` | `Precision@K`, `Recall@K`, `NDCG@K`, `MRR` metrics and a clearly flagged synthetic software test fixture (no fabricated ground truth). |

## Provisional Scoring Formula (`provisional-v1`)

```text
Final Score =
    0.40 × Semantic Similarity
  + 0.30 × Skills Compatibility
  + 0.20 × Experience Compatibility
  + 0.10 × Mandatory Requirements Compatibility
```

- All subscores are normalized to **[0, 100]** (never multiplied by 100 again in the frontend).
- **Missing components:** Never silently turned into `0` or `100`. Unavailable dimensions stay `None`, emit a warning, and effective weights are transparently renormalized across available dimensions (`scoring_breakdown`).
- **Semantic reference measurement:** `semantic_cosine_raw` always preserves the exact unscaled E5 cosine similarity (`[-1, 1]`). `semantic_score_mode` controls mapping into the `0.40` slot:
  - `"raw_cosine_0_100"` *(default)*: clamped `cos × 100` for formula compatibility (NOT a calibrated compatibility percentage).
  - `"linear_calibrated"`: explicit caller-supplied `[semantic_calibration_min, semantic_calibration_max]`.
  - `"none"`: exposes `semantic_cosine_raw` only and excludes semantic from total score.
- **Hard rejection:** Disabled by default (`enforce_hard_rejection=False`). Missing or `to_verify` fields never trigger automatic rejection.

## C3 Skills & Experience Rules

- **`skill_details` is authoritative:** When `skill_id` is non-null, matching compares directly by canonical ESCO UUID; when `skill_id` is `null` (e.g., `AWS`, `Docker`), matching compares by normalized name.
- **Two-pass matching:** Pass 1 matches `exact`/`alias` (`credit=1.0`); Pass 2 matches `related` ESCO skills (`credit=0.5`, configurable) using only unconsumed candidate skills and requiring either a shared ESCO `skill_group` or ≥ 3 shared essential occupations.
- **`missing_skills` vs `to_verify_skills`:** Unmatched skills on complete structured profiles are confirmed missing (`missing_skills`). Unmatched skills on extracted profiles (C3 or free-text extraction) are marked **`to_verify_skills`** (*à vérifier*).
- **Experience & internships:** `years_experience = null` means unknown (never `0`). Estimated durations preserve `experience_is_estimated=true` and `experience_reference_date`. Internships remain strictly separate (`internships_count`).

## Persistent E5 Embedding Cache (`embedding_cache.py`)

Location: `models/matching_cache/` (override via `TALENTFLOW_MATCHING_CACHE_DIR`), **gitignored** via `models/matching_cache/.gitignore`.

Files:
- `candidate_embeddings.npy`: `float32` matrix of shape `(N, 768)`, L2-normalized.
- `candidate_embeddings_meta.json`: compatibility signature + `candidate_id -> {row, text_hash, source}`.

### Cache Key & Invalidation Strategy
- **Signature:** `(schema_version, model_name, model_revision, max_seq_length, passage_prefix, embedding_dim)`. Any mismatch invalidates the store cleanly so incompatible vector spaces are never mixed.
- **Per-candidate key:** `(candidate_id, sha256(passage_text))`. Only **new** or **modified** profiles are passed to `engine.encode_passages()`.
- **Deletions:** `provider.prune_persistent_cache(active_ids)` compacts removed candidates atomically.
- **Concurrency & safety:** `threading.RLock` + atomic temp-file writes (`os.replace`) + validation of shape, dtype, finite values, and row indices on load (corrupt files warn and rebuild safely).
- **Default isolation:** `get_shared_c2_provider()` enables disk persistence by default (`enable_persistent_cache=True`). Direct `C2E5EmbeddingProvider(engine=...)` instances keep `persist_dir=None` so unit tests never pollute the real cache.

## FastAPI Endpoints (`backend/routers/matching.py`)

- `POST /api/matching` — **C5 / `API_CONTRACTS.md` compatibility alias**: accepts `{candidate_id, job_id, config?}`, loads real profiles, reuses `match_candidate()`, returns `score` (`0..1`), `final_score_100` (`0..100`), `semantic_cosine_raw`, string `matched_skills`, detailed `matched_skill_details`, `missing_skills`, `to_verify_skills`, and `explanation`.
- `POST /api/matching/compare` — accepts `{candidate, job, config?}` and returns full `MatchResult` (`0..100`).
- `GET /api/matching/jobs/{job_id}` — read-only full `JobOfferProfile` from PostgreSQL.
- `GET /api/matching/candidates/{candidate_id}` — read-only full `CandidateProfile` (C3 + DB metadata).

## Collective Dependencies & Deployment

Install both root and C2 ML dependencies in a Linux/Docker Python 3.12 environment:

```bash
pip install -r requirements.txt -r requirements-search.txt
```

Required environment variables (documented in `.env.example`):
- `DATABASE_URL`
- `TALENTFLOW_MATCHING_CACHE_DIR` (default `models/matching_cache`, gitignored)
- `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (once `intfloat/multilingual-e5-base` revision `d128750597153bb5987e10b1c3493a34e5a4502a` is cached)

> **Note:** No backend/frontend `Dockerfile` exists yet on `main` (only `postgres:16` is in `docker-compose.yml`). For Linux container deployment, use `python:3.12-slim`, install `requirements.txt` + `requirements-search.txt`, mount `data/processed/`, HF cache, and `models/matching_cache/`.

## Running & Testing

```powershell
# Offline Hugging Face mode (recommended once E5 weights are cached locally)
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"

# Start API (port 8001 matches frontend/vite.config.js proxy)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload

# Run tests
python -m pytest --rootdir=. tests/test_persistent_cache.py tests/test_skills_matching.py tests/test_experience_matching.py tests/test_matching.py tests/test_recommendations.py tests/test_evaluation.py tests/test_c2_c3_integration.py tests/test_preprocessing.py -v
python -m pytest --rootdir=. tests/test_api.py -v
```
