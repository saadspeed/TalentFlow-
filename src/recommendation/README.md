# Module 5 — Candidate Recommendations and Ranking (`src/recommendation`)

Implements candidate ranking and top-K recommendation for TalentFlow AI, owned by **Team Member 4**.

## Public Interface

```python
from src.recommendation import recommend_candidates

response = recommend_candidates("job_00030", top_k=10, source="real")
```

Module 5 **exclusively reuses Module 4's `MatchingEngine`** — it never defines a second scoring formula.

## Architecture & Data Sources

| File | Responsibility |
|---|---|
| `schemas.py` | `CandidateSource` (`real`, `synthetic`, `both`), `RecommendationItem`, `RecommendationResponse`. |
| `ranker.py` | `RecommendationService`, `JobNotFoundError`, read-only PostgreSQL + C3 loaders, and public `recommend_candidates(job_id, top_k)`. |

- **`source="real"` (default):** Loads all **2,647** official C3 profiles (`data/processed/resumes/candidates_enriched.json`) enriched read-only with PostgreSQL `candidates` metadata (`category`, `source_id`, `source_dataset`). By default `include_resume_text=False` preserves C3's concise structured representation for E5 encoding (avoiding >512-token truncation and cutting cold CPU encoding time by ~3.4×). Falls back safely to PostgreSQL raw rows if `candidates_enriched.json` is missing, or C3 alone if PostgreSQL is unreachable.
- **`source="synthetic"` / `source="both"`:** Loads synthetic Parquet profiles with `is_synthetic=True`, `source_id=<resume_id>`, and `candidate_id=synth_<resume_id>` so real and synthetic candidates are never confused.

## Key Behaviors

1. **Single job feature extraction:** Calls `MatchingEngine.prepare_job()` once per request.
2. **Persistent C2 E5 embedding reuse:** Uses Module 4's shared `C2E5EmbeddingProvider` + `PersistentEmbeddingCache` (`models/matching_cache/`). After the first cold encode, server restarts reuse all 2,647 cached vectors with **0 re-encoded profiles**; only new or modified profiles are re-encoded.
3. **Deduplication & caching:** Request-scoped cache keyed by `(candidate_id, job_id)` prevents scoring duplicate candidates twice.
4. **Deterministic tie-breaking:**
   1. Non-hard-rejected candidates before hard-rejected candidates.
   2. Available `final_score` descending (`None` placed last).
   3. Available `skills_score` descending.
   4. Ascending `candidate_id`.
5. **Validation & error handling:**
   - Unknown `job_id` → `JobNotFoundError` (HTTP `404`).
   - Invalid `top_k` (`< 1`, `> 200`, bool, non-int) → `ValueError` (HTTP `422`).
   - Empty candidate pool → `recommendations=[]` with explicit warning.

## FastAPI Endpoint (`backend/routers/recommendations.py`)

`GET /api/recommendations/{job_id}?top_k=10` (also accepts `limit=10` as a deterministic C5 / `API_CONTRACTS.md` alias; conflicting `top_k` and `limit` values return HTTP `422`).

Query parameters:
- `top_k` (`1..200`, default `10`)
- `limit` (`1..200`, optional alias for `top_k`)
- `offset` (`>= 0`, default `0`)
- `source`: `real` (default), `synthetic`, or `both`
- `synthetic_limit` (optional `1..10000`)
- `min_score` (optional `0..100`)
- `exclude_hard_rejected` (default `false`)

Example request:
```bash
curl "http://127.0.0.1:8001/api/recommendations/job_00030?top_k=10&source=real"
```

## Running Tests

```powershell
python -m pytest --rootdir=. tests/test_recommendations.py tests/test_c2_c3_integration.py tests/test_persistent_cache.py -v
python -m pytest --rootdir=. tests/test_api.py -v
```
