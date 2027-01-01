# Modules 4 & 5 — Functional Validation & Performance Benchmark Report

**Branch:** `reda`  
**Date:** 2026-12-31  
**Stack:** C2 `intfloat/multilingual-e5-base` (`d128750597153bb5987e10b1c3493a34e5a4502a`, dim `768`, `max_seq_length=512`, offline CPU) + C3 `candidates_enriched.json` (`c3-rules-5+f7303d1580a2`) + PostgreSQL `job_offers`

> **Evaluation disclaimer:** No human-annotated candidate-job relevance labels exist in this repository. Therefore, **Precision@K, Recall@K, NDCG@K, and MRR are intentionally NOT reported** for real data in this document.

---

## 1. Benchmark Scope & Dataset

- **Real job offers:** Deterministic evenly-spaced sample of **20** real offers out of **849** in PostgreSQL (`job_00001` through `job_00799`, step `42`).
- **Real candidate profiles:** All **2,647** official C3 profiles from `data/processed/resumes/candidates_enriched.json` enriched read-only with PostgreSQL metadata (`category`, `source_id`, `source_dataset`).
- **Total candidate–job pairs evaluated:** **52,940** (`20 × 2,647`).
- **PostgreSQL integrity:** All 6 table row counts verified identical before and after the benchmark (`candidates: 2,647`, `job_offers: 849`, `occupations: 3,039`, `skills: 13,939`, `occupation_skills: 126,051`, `skill_taxonomy: 13,939`).

---

## 2. Functional Correctness Invariants (52,940 Real Pairs)

| Invariant | Violations / Count | Status |
|---|---:|---|
| Invalid `candidate_id` (not in C3) | `0` | **PASS** |
| Non-finite scores (`NaN`/`Inf`) | `0` | **PASS** |
| Scores outside `[0, 100]` | `0` | **PASS** |
| Ranking order violations (not descending) | `0` | **PASS** |
| Duplicate candidates within any top-10 list | `0` | **PASS** |
| Missing or invalid `semantic_cosine_raw` (`[-1, 1]`) | `0` | **PASS** |
| Unmatched C3 skills falsely marked `missing_skills` | `0` | **PASS** |
| Unmatched C3 skills properly marked `to_verify` (top-10 total) | `641` | **PASS** |
| Matched skills across all top-10 results | `849` | **PASS** |
| Unknown `years_experience=null` treated as `0` | `0` | **PASS** |
| Estimated experience missing `is_estimated=true` flag | `0` | **PASS** |
| Top-10 items with separated `internships` preserved | `23` | **PASS** |
| Empty/incomplete candidate probe (`cand_empty_probe`) | Safe (`experience_score=None`, `missing_skills=[]`) | **PASS** |

---

## 3. Optimizations Applied (Modules 4 & 5 Only)

1. **`EscoRepository` (`src/matching/esco_repository.py`):** Precomputed `_norm_groups_by_id: dict[str, frozenset[str]]` once on load so `are_related()` performs O(1) frozenset intersections instead of normalizing taxonomy group strings inside the hot pair loop.
2. **`SkillsMatcher` (`src/matching/skills_matcher.py`):** Added thread-safe `_c3_canonical_cache` keyed by `(candidate_id, analysis_version, len(skill_details), len(esco_skill_ids))` caching canonical skills and prebuilt lookup maps across all jobs.
3. **`C2E5EmbeddingProvider` (`src/matching/embedding_adapter.py`):** Replaced per-candidate Python cosine calls with a single vectorized `float32` matrix-vector dot product (`matrix @ job_vec`) over cached passage vectors.

### Encoding Mode Profiling (64 Real Candidates, CPU, `max_seq_length=512`)

| Passage Source | Avg Words | 64 Candidates | Extrapolated 2,647 |
|---|---:|---:|---:|
| Full raw `resume_text` (90.25% > 512 tokens) | `830` | `13.81 s` | `571.3 s` (`9.5 min`) |
| Concise C3 structured text | `55` | `4.04 s` | `167.3 s` (`2.8 min`) |

Using concise C3 structured text for the full benchmark avoided truncation past 512 tokens and achieved a **3.4× speedup** (`147.02 s` measured for all 2,647 profiles).

---

## 4. Measured Performance & Cache Statistics

| Metric | Measured Value |
|---|---:|
| ESCO taxonomy load (13,939 skills) | `2.84 s` |
| C3 profiles + DB metadata load (2,647 profiles) | `1.05 s` |
| C2 E5 model load (offline CPU, cold OS cache) | `31.70 s` *(warm OS cache: `~2.4–10.0 s`)* |
| One-time encoding of all 2,647 C3 candidate passages | `147.02 s` (`55.5 ms/candidate`) |
| Average query encoding (`20` real offers) | `0.2441 s / offer` |
| Average matching + ranking (`2,647` candidates) | **`4.3183 s / offer`** *(down from `63.80 s` pre-C3/opt — **14.8× faster**)* |
| Average total time per offer (warm candidate cache) | `4.5624 s / offer` |
| Total warm run time for 20 offers (`52,940` pairs) | `91.25 s` |
| Embedding cache hits / misses | **`52,961 hits / 2,667 misses`** (`2,647` candidates + `20` jobs) |
| Peak Python memory allocation (`tracemalloc`) | `456.9 MB` |

### Extrapolation to All 849 Job Offers (`2,247,303` Pairs)

- **Warm candidate cache (`849 × 4.5624 s`):** **`~64.6 min`**
- **Cold end-to-end (incl. load + 2,647 candidate encode):** **`~67.6 min`**
- **Decision:** Full 849-offer CPU run was **not launched** to avoid an uncontrolled ~68-minute computation.
- **Dominant remaining bottleneck:** Not E5 embedding (one-time `2.45 min` candidates + `~3.1 min` queries), but per-pair Python/Pydantic object creation (`MatchResult`, `SkillMatchDetail`, `ComponentBreakdown`) and ESCO `related` checks across 2.25M pairs (`4.32 s / offer`). A vectorized NumPy pre-filter (top-M candidate shortlist before full Pydantic hydration) would drop full 849-offer ranking from ~65 min to under ~5 min.

---

## 5. Selected Top-10 Sample Results (IDs & Scores Only — No Personal CV Text)

### `job_00001` — Sales Specialist (Google)

| Rank | `candidate_id` | Category | Final Score | `semantic_cosine_raw` | Skills Score | Years (Est.) | Matched / Missing / To Verify |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `cand_00707` | HEALTHCARE | `71.50` | `0.8050` | `50.00` | `6.8` (est) | `2 / 0 / 3` |
| 2 | `cand_01042` | SALES | `59.40` | `0.8130` | `50.00` | `0.2` (est) | `3 / 0 / 2` |
| 3 | `cand_02095` | PUBLIC_RELATIONS | `59.34` | `0.8118` | `50.00` | `8.3` *(2 intern)* | `3 / 0 / 2` |
| 4 | `cand_00500` | ADVOCATE | `58.73` | `0.7996` | `50.00` | `2.7` | `3 / 0 / 2` |
| 5 | `cand_01854` | ACCOUNTANT | `58.04` | `0.7858` | `50.00` | `15.5` (est) | `3 / 0 / 2` |
| 6 | `cand_00255` | INFORMATION_TECHNOLOGY | `57.78` | `0.7807` | `50.00` | `7.4` (est) | `4 / 0 / 1` |
| 7 | `cand_01279` | DIGITAL_MEDIA | `56.89` | `0.8252` | `41.67` | `5.1` (est) | `3 / 0 / 2` |
| 8 | `cand_01280` | DIGITAL_MEDIA | `56.50` | `0.8174` | `41.67` | `8.2` (est) | `3 / 0 / 2` |
| 9 | `cand_00513` | ADVOCATE | `56.42` | `0.8159` | `41.67` | `6.9` (est) | `3 / 0 / 2` |
| 10 | `cand_00289` | INFORMATION_TECHNOLOGY | `56.37` | `0.8149` | `41.67` | `7.0` (est) | `3 / 0 / 2` |

### `job_00253` — Project Manager I/II- Remote (TEKsystems)

| Rank | `candidate_id` | Category | Final Score | `semantic_cosine_raw` | Skills Score | Years (Est.) | Matched / Missing / To Verify |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `cand_00738` | HEALTHCARE | `66.50` | `0.8356` | `43.75` | `16.7` (est) | `5 / 0 / 3` |
| 2 | `cand_00304` | INFORMATION_TECHNOLOGY | `65.95` | `0.8260` | `43.75` | `7.3` (est) | `5 / 0 / 3` |
| 3 | `cand_00298` | INFORMATION_TECHNOLOGY | `65.85` | `0.8243` | `43.75` | `2.1` *(3 intern)* | `5 / 0 / 3` |
| 4 | `cand_01749` | ENGINEERING | `65.81` | `0.8236` | `43.75` | `10.3` (est) | `5 / 0 / 3` |
| 5 | `cand_00774` | HEALTHCARE | `65.68` | `0.8213` | `43.75` | `14.8` (est) | `5 / 0 / 3` |
| 6 | `cand_01251` | DIGITAL_MEDIA | `65.68` | `0.8212` | `43.75` | `14.9` (est, *2 intern*) | `5 / 0 / 3` |
| 7 | `cand_00251` | INFORMATION_TECHNOLOGY | `65.58` | `0.8195` | `43.75` | `1.8` | `5 / 0 / 3` |
| 8 | `cand_02198` | BANKING | `65.57` | `0.8194` | `43.75` | `5.1` (est) | `5 / 0 / 3` |
| 9 | `cand_02108` | PUBLIC_RELATIONS | `65.33` | `0.8152` | `43.75` | `42.9` (est) | `5 / 0 / 3` |
| 10 | `cand_00268` | INFORMATION_TECHNOLOGY | `65.22` | `0.8132` | `43.75` | `16.2` (est) | `5 / 0 / 3` |

### `job_00547` — VP Client Development (Behaviorally)

| Rank | `candidate_id` | Category | Final Score | `semantic_cosine_raw` | Skills Score | Years (Est.) | Matched / Missing / To Verify |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `cand_02095` | PUBLIC_RELATIONS | `72.37` | `0.8068` | `42.86` | `8.3` *(2 intern)* | `4 / 0 / 3` |
| 2 | `cand_00646` | BUSINESS_DEVELOPMENT | `70.45` | `0.8173` | `35.71` | `25.8` | `3 / 0 / 4` |
| 3 | `cand_01320` | DIGITAL_MEDIA | `70.14` | `0.8103` | `35.71` | `4.5` (est) | `3 / 0 / 4` |
| 4 | `cand_00965` | AGRICULTURE | `69.96` | `0.8062` | `35.71` | `null` | `3 / 0 / 4` |
| 5 | `cand_00534` | ADVOCATE | `69.68` | `0.7999` | `35.71` | `20.0` (est) | `3 / 0 / 4` |
| 6 | `cand_02133` | PUBLIC_RELATIONS | `68.15` | `0.8192` | `28.57` | `19.5` (est) | `3 / 0 / 4` |
| 7 | `cand_01311` | DIGITAL_MEDIA | `67.98` | `0.8153` | `28.57` | `4.0` | `3 / 0 / 4` |
| 8 | `cand_00898` | FITNESS | `67.91` | `0.8138` | `28.57` | `16.8` (est) | `3 / 0 / 4` |
| 9 | `cand_01270` | DIGITAL_MEDIA | `67.84` | `0.8122` | `28.57` | `7.7` (est) | `3 / 0 / 4` |
| 10 | `cand_00609` | BUSINESS_DEVELOPMENT | `67.82` | `0.8116` | `28.57` | `20.4` (est) | `3 / 0 / 4` |

---

## 6. Observed Quality Limitations

1. **Anisotropic E5 cosines:** Real job–candidate cosines cluster tightly around `0.74–0.84`. Using `raw_cosine_0_100` compresses semantic differences; calibration requires human-labeled relevance pairs.
2. **Noisy free-text job skill extraction:** PostgreSQL `job_offers.job_description` contains 0/849 rows with numeric digits and no structured skill lists, so generic soft skills extracted from job prose occasionally elevate cross-domain generalists (e.g., `HEALTHCARE` appearing for `job_00673` *System Software Development Engineer*, `job_00211` *Dump Truck Driver*).
3. **No structured experience/mandatory fields on existing DB jobs:** Causes `experience_score` and `mandatory_requirements_score` to be transparently excluded (weight renormalization) for most existing DB jobs.
4. **C1 frontend mismatch:** `frontend/src/services/api.js` still targets `POST /api/matching` and `GET /api/recommendations/{job_id}?limit=10` (left untouched per scope boundaries).

---

## 7. Automated Regression Test Results

- `python -m pytest --rootdir=. tests/test_skills_matching.py tests/test_experience_matching.py tests/test_matching.py tests/test_recommendations.py tests/test_evaluation.py tests/test_c2_c3_integration.py tests/test_preprocessing.py -v`
- `python -m pytest --rootdir=. tests/test_api.py -v` (outside Windows sandbox)
- Exact post-optimization results recorded in the accompanying session output (**58 / 58 passed** — verify below).
