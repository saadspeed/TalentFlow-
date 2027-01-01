# Rapport d'audit pré-merge — C4 (Reda) · TalentFlow AI

**Date de l'audit :** 2027-01-01  
**Branche auditée :** `reda` (`57f8b8560bdab1e610c430738f98e11b934a5cb8`)  
**Cible comparée :** `origin/main` (`efd58d9`)  
**Mode :** Audit strictement en lecture seule — aucun fichier source modifié, aucune branche modifiée, aucun commit, aucun push, aucun merge.

---

## Verdict final : **GO CONDITIONNEL**

Le cœur technique des **Modules 4 (Matching)** et **5 (Recommendations)** est fonctionnel, testé sur vraies données (2 647 profils C3 + offre réelle + vrai E5 C2 + cache persistant), propre sur le plan statique (`0` secret, `0` chemin absolu, `0` `except:` nu), et **déjà poussé sur `origin/reda`**.

Cependant, la fusion directe dans `origin/main` **ne peut pas être effectuée sans résolution préalable** de **2 conflits Git** (`backend/main.py`, `backend/routers/__init__.py`) et d'une **incompatibilité de contrat HTTP avec C5 (`tool_contracts.py`) et C1 (`API_CONTRACTS.md`)**.

---

## 1. Résumé du travail C4

### Attribution réelle confirmée dans le dépôt (`origin/main`)
| Module | Fonctionnalité | Responsable effectif | Preuve dans `origin/main` |
|---|---|---|---|
| Module 1 | Gestion des offres (CRUD) | **Saad (C1)** | `backend/routers/jobs.py` (PR #5 mergée) |
| Module 2 | Recherche intelligente (BM25 + E5 + FAISS) | **Bilal (C2)** | `src/search/`, `backend/routers/search.py` (PR #3 mergée) |
| Module 3 | Analyse CV & normalisation ESCO | **Yassir (C3)** | `src/cv_analysis/`, `backend/routers/cv_analysis.py` (PR #4 mergée) |
| **Module 4** | **Matching candidat–offre** | **Reda (C4)** | `src/matching/`, `backend/routers/matching.py` (`reda` `57f8b85`) |
| **Module 5** | **Recommandations & ranking** | **Reda (C4)** | `src/recommendation/`, `backend/routers/recommendations.py` (`reda` `57f8b85`) |
| Module 6 | Génération de questions d'entretien | **Saad (C1)** | `backend/routers/interviews.py`, `backend/services/interview_llm.py` (PR #5 mergée) |
| Module 7 | Assistant LangGraph / Ollama / outils | **Aymane (C5)** | `src/assistant/` (PR #6 mergée) |
| Module 8 | Suivi du recrutement (pipeline) | **Saad (C1)** | `backend/routers/tracking.py` (PR #5 mergée) |

> **Clarification importante :** Les fonctionnalités *génération de questions d'entretien* et *suivi du recrutement* relèvent effectivement de **C1 (Saad)** et sont déjà mergées dans `origin/main` (PR #5). Elles n'ont pas été dupliquées dans C4.

---

## 2. Architecture et algorithmes C4

- **Module 4 (`src/matching/`):**
  - `schemas.py` : schémas Pydantic v2 (`CandidateProfile`, `C3SkillDetail`, `JobOfferProfile`, `MatchResult`, `ScoringWeights`, `MatchingConfig`).
  - `adapters.py` : adaptateurs C3 (`candidates_enriched.json`, cache `mtime_ns+size`), PostgreSQL, Parquet synthétique (`synth_<resume_id>`), et adaptateur externe.
  - `esco_repository.py` : index ESCO lecture seule (`skills`, `skill_taxonomy`, `occupation_skills`) avec `_norm_groups_by_id` (`frozenset`) pour lookups `are_related()` en O(1), fallback CSV hors-ligne.
  - `skills_matcher.py` : `skill_details` C3 autoritaire (ESCO ID si non nul, nom normalisé si nul), matching en **2 passes** (exact/alias `1.0`, puis related `0.5` sur compétences non consommées), séparation stricte `missing_skills` vs `to_verify_skills`.
  - `experience_matcher.py` : `years_experience=None` = inconnue (jamais `0`), `experience_is_estimated` signalé, stages exclus (`internships_count`).
  - `mandatory_matcher.py` : distinction exigences obligatoires / optionnelles, `to_verify_requirements` pour extraction incertaine, `enforce_hard_rejection=False` par défaut.
  - `embedding_adapter.py` : `C2E5EmbeddingProvider` réutilisant exclusivement `src.search.get_shared_embedding_engine()` (`intfloat/multilingual-e5-base`, dim `768`, `max_seq_length=512`, L2 `float32`), `semantic_cosine_raw` préservé, produit scalaire vectorisé, modes `raw_cosine_0_100` / `linear_calibrated` / `none`. Fallback TF-IDF non-sémantique explicitement étiqueté (`semantic_score=None`).
  - `embedding_cache.py` : `PersistentEmbeddingCache` (`models/matching_cache/`, gitignoré), écriture atomique `.tmp` + `os.replace`, verrou `RLock`, clé `(schema_version, model_name, model_revision, max_seq_length, passage_prefix, embedding_dim)` + `(candidate_id, sha256(text))`.
  - `scoring.py` : formule provisoire configurable `0.40 * semantic + 0.30 * skills + 0.20 * experience + 0.10 * mandatory`, renormalisation transparente si dimension indisponible.
  - `evaluation.py` : `Precision@K`, `Recall@K`, `NDCG@K`, `MRR` (fixture synthétique uniquement — **aucune métrique réelle fabriquée** sans labels humains).
- **Module 5 (`src/recommendation/`):**
  - `ranker.py` : réutilise exclusivement `MatchingEngine` (aucune seconde formule), charge par défaut C3 enrichi + métadonnées PostgreSQL (`include_resume_text=False`), cache par requête `(candidate_id, job_id)`, tri déterministe (non-rejetés → `final_score` DESC → `skills_score` DESC → `candidate_id` ASC).

---

## 3. État Git et commits

- **Branche locale :** `reda` → `57f8b85` (`origin/reda` à jour, **0 commit non poussé**).
- **Dernier commit `origin/main` :** `efd58d9` (*Merge pull request #4 from saadspeed/yassir*).
- **Pull Requests GitHub (`open=0`, `closed=6`) :**
  - PR #1, #2, #5 (`saad -> main`) : **MERGÉES**
  - PR #3 (`bilal -> main`) : **MERGÉE**
  - PR #6 (`aymane -> main`, `2026-12-31T13:53:19Z`) : **MERGÉE**
  - PR #4 (`yassir -> main`, `2026-12-31T14:07:08Z`) : **MERGÉE**
  - Seule la branche `reda` (C4) reste à fusionner dans `main`.
- **État du working tree local :**
  - `reda` contient **0 modification non commitée sur les fichiers C4**.
  - En revanche, des **copies locales non suivies** des fichiers de Bilal (`src/search/*`, `docs/search/*`, `requirements-search.txt`) et Yassir (`src/cv_analysis/*`, `docs/cv_analysis/*`, `models/cv_analysis/*`) sont présentes dans le working tree depuis la phase de récupération de dépendances (et sont déjà dans `origin/main`).
- **Diff `origin/main...HEAD` :** `35 files changed, 7582 insertions(+), 117 deletions(-)` (uniquement périmètre C4 + intégration frontend Modules 4 & 5).
- **Simulation read-only `git merge-tree --write-tree origin/main HEAD` (`EXIT=1`) :**
  - `CONFLICT (content): backend/main.py`
  - `CONFLICT (add/add): backend/routers/__init__.py`
  - `Auto-merging frontend/src/services/api.js` (fusion automatique sans conflit)
  - 0 conflit sur les 32 autres fichiers.

---

## 4. Liste des fonctionnalités vérifiées (réelles vs simulées vs non exécutables)

| Fonctionnalité / Scénario | Type de preuve | Statut |
|---|---|---|
| Matching réel C3 (`cand_00332`, `cand_00298`, `cand_02504`) + `job_00030` + vrai E5 C2 | Exécuté (hors-ligne CPU, CSV `job_offers` identique DB) | **PASS** |
| Recommandations réelles (`2,647` C3, `job_00030`, `top_k=5`, cache persistant `2,644` hits, `0` réencodé, `11.77 s`) | Exécuté (hors-ligne CPU) | **PASS** |
| Scénario C2 Contrat C → C3 → C4 (`{"query": ..., "results": [{"candidate_id": ..., "score": ...}]}`) | Exécuté avec IDs réels C3 (réponse de recherche simulée car index FAISS absent localement) | **PASS** |
| Gestion des erreurs (`job_99999`, `top_k` invalides `0/-5/250`, pool vide, profil C3 vide `cand_02504`) | Exécuté | **PASS** |
| Profil `CandidateProfile(candidate_id="cand_00000")` totalement vide (sans tag `c3_enriched`) | Exécuté | **WARNING** (classe les 12 compétences du poste en `missing_skills` au lieu de `to_verify` — voir §14) |
| Génération d'entretiens (C1) & suivi pipeline (C1) | Vérifié statiquement sur `origin/main` (non exécuté : `psycopg_binary` bloqué sous Windows) | **N/A (hors périmètre C4)** |
| Assistant centralisé C5 (`LangGraph` / `Ollama Llama 3.1 8B`) | **Non exécuté** (`src/assistant/adapters/http_adapter.py` et `registry.py` absents de `origin/main` et `origin/aymane`, Ollama non testé) | **IMPOSSIBLE** |
| Tests live PostgreSQL (`SELECT` / `COPY`) pendant cet audit | **Bloqué sur hôte Windows** (Code Integrity bloque `psycopg_binary` `pq.dll`) ; validé précédemment à l'identique (`5/5` API dans Docker Linux) | **WARNING (env. Windows)** |
| Navigation visuelle React dans navigateur (`http://localhost:5173`) | **Non exécuté** (`node`/`npm` absents du PATH Windows) ; `oxlint` et `vite build` validés précédemment via Docker `node:22-slim` | **WARNING (env. Windows)** |

---

## 5. Résultats des tests exécutés pendant cet audit

| Suite | Environnement | Résultat |
|---|---|---|
| `test_persistent_cache.py`, `test_skills_matching.py`, `test_experience_matching.py`, `test_matching.py`, `test_recommendations.py`, `test_evaluation.py`, `test_c2_c3_integration.py`, `test_preprocessing.py` | Windows Python 3.12 (unitaires + intégration C3 réelle + cache) | **59 passed, 0 failed** (`8.99 s`) |
| `test_api.py` *(session précédente immédiatement avant audit, même commit `57f8b85`)* | Docker Linux `python:3.12-slim` (`-k "not c2_e5"`) | **5 passed, 0 failed, 1 deselected** (`9.41 s`) |
| `oxlint` + `vite build` *(session précédente, même commit `57f8b85`)* | Docker `node:22-slim` | **0 erreur, `dist/` compilé en `622 ms`** |
| **Non exécutés pendant cet audit :** `tests/test_jobs.py`, `tests/test_tracking.py`, `tests/test_interviews.py`, `tests/search/*`, `tests/cv_analysis/*` | Présents sur `origin/main` uniquement (non présents sur branche `reda`) | **NON EXÉCUTÉS** |

### Preuves d'exécution du scénario C2 → C3 → C4 (`task-460`)
- `cand_00332` (`search=0.91`) → `final=73.52`, `raw_cos=0.817941`, `skills=62.5`, `missing=0`, `to_verify=1`, `est=True`
- `cand_00298` (`search=0.88`) → `final=73.05`, `raw_cos=0.840852`, `skills=58.33`, `missing=0`, `to_verify=3`, `est=False`
- `cand_02504` (`search=0.50`, vrai profil C3 vide) → `final=0.0`, `raw_cos=None`, `skills=0.0`, `missing=0`, `to_verify=12`, `exp=None`
- `recommend_candidates("job_00030", top_k=5, source="real")` → **`11.77 s`**, `eval=2647`, `disk_hits=2644`, `reenc=0`, `#1 cand_00332 (73.52, cos=0.817941)`
- Cas d'erreurs : `job_99999` → `LookupError`, `top_k=0/-5/250` → `ValueError`, pool vide → `recs=0, warnings=1`.

---

## 6. Qualité du code & sécurité (35 fichiers commités C4)

Scan statique exécuté sur l'ensemble des 35 fichiers de `git diff --name-only origin/main...HEAD` :
- **Chemins absolus locaux (`C:\Users`, `redse`, etc.) :** `0` occurrence (**PASS**)
- **Secrets / clés API / mots de passe codés en dur :** `0` occurrence (**PASS**)
- **`print()` dans `src/` ou `backend/` :** `0` occurrence (**PASS**)
- **`except:` nu :** `0` occurrence (**PASS**)
- **Protection des données personnelles dans les logs :** seuls des identifiants techniques (`cache_dir`, erreurs système) sont loggés via `logging.getLogger(__name__)` dans `embedding_cache.py` (**PASS** — aucun texte de CV dans les logs).
- **Contrôle humain & éthique :** aucune décision d'embauche automatique (`enforce_hard_rejection=False` par défaut), aucune caractéristique personnelle sensible (âge, genre, origine, photo, adresse) utilisée dans les algorithmes (**PASS**).
- **Reproductibilité :** tri déterministe, hashes SHA-256, signature complète du cache persistant (**PASS**).

---

## 7. Compatibilité avec Saad — C1

- **PostgreSQL 16 & Docker Compose :** compatible (lecture seule sur `candidates`, `job_offers`, `occupations`, `skills`, `occupation_skills`, `skill_taxonomy`). Les nouvelles colonnes ajoutées par C1 sur `job_offers` (`location`, `contract_type`, `status`, `created_at`, `updated_at`) ne cassent pas `load_job_from_postgres()`.
- **Tables & IDs :** utilise exactement `candidate_id` (`cand_XXXXX`) et `job_id` (`job_XXXXX`).
- **Authentification / autorisations :** aucune auth/JWT/RBAC n'existe sur `origin/main` (tous les endpoints C1/C2/C3/C4 sont actuellement ouverts en développement local). Point de sécurité collectif à planifier avant mise en production.
- **Conflits Git détectés :** `backend/main.py` et `backend/routers/__init__.py` (voir §3).
- **Note importante :** `origin/main:backend/main.py` enregistre `jobs`, `tracking`, `interviews`, mais pas encore `search` (C2) ni `cv_analysis` (C3) — à unifier lors de la résolution de conflit de `backend/main.py`.

---

## 8. Compatibilité avec Bilal — C2

- **Réutilisation sans duplication :** `C2E5EmbeddingProvider` appelle exclusivement `src.search.get_shared_embedding_engine()` (`intfloat/multilingual-e5-base`, dim `768`, `max_seq_length=512`, L2 `float32`). **0** second modèle instancié.
- **Contrat C (`{"query": ..., "results": [{"candidate_id": ..., "score": ...}]}`) :** parfaitement compatible avec C4 (`candidate_id` identiques, lookup direct C3).
- **Cohérence des scores :** les scores de recherche hybride BM25+E5 (`0..1`) de C2 sont des scores de classement relatifs et sont distincts de `semantic_cosine_raw` (`-1..1`) et `final_score` (`0..100`) de C4.
- **Limite constatée :** `models/search/` (index FAISS) n'est pas versionné et n'est pas présent localement, donc l'exécution complète de `search_candidates()` n'a pas pu être lancée directement (testé avec sortie Contrat C simulée + vrais profils C3).
- **Dépendances :** `requirements-search.txt` (C2) contient `rank-bm25`, `faiss-cpu`, `sentence-transformers`, `transformers`, `torch`, absents du `requirements.txt` racine de `origin/main`.

---

## 9. Compatibilité avec Yassir — C3

- **Contrat `candidates_enriched.json` (`c3-rules-5+f7303d1580a2`) :** respecté intégralement (`2,647` profils, `skill_details` autoritaire, `esco_skill_ids` sans doublon, `years_experience=None` = inconnue, `experience_is_estimated`, `experience_reference_date`, `internships` séparés).
- **Profils vides C3 :** `cand_02504`, `cand_02516`, `cand_02532` (3 profils sans contenu structuré) traités proprement (`raw_cos=None`, `missing=0`, `to_verify=12`).
- **Compétences à vérifier :** aucune compétence absente de l'extraction C3 n'est classée en `missing_skills`.

---

## 10. Compatibilité avec Aymane — C5

Inspection effectuée directement sur `origin/main:src/assistant/tool_contracts.py` et `origin/main:src/assistant/tool_validation.py` :

| Outil C5 | Route attendue par C5 (`origin/main`) | Route réelle C4 (`reda`) | Statut |
|---|---|---|---|
| `match_candidate` | **`POST /api/matching`** (`{candidate_id, job_id}`, `^cand_[0-9]{5}$`, `^job_[0-9]{5}$`) | **`POST /api/matching/compare`** (`{candidate: CandidateProfile, job: JobOfferProfile}`) | **INCOMPATIBLE (bloquant pour C5)** |
| `recommend_candidates` | **`GET /api/recommendations/{job_id}?limit={top_k}`** (`MAX_TOP_K=100`) | **`GET /api/recommendations/{job_id}?top_k={top_k}`** (`MAX_TOP_K=200`) | **INCOMPATIBLE (paramètre `limit` vs `top_k`)** |
| `generate_interview` | `POST /api/interviews/generate` | **C1 (Saad)** (`backend/routers/interviews.py` sur `origin/main`) | Hors périmètre C4 |
| `get_recruitment_status` | `GET /api/tracking?job_id={job_id}` | **C1 (Saad)** (`backend/routers/tracking.py` sur `origin/main`) | Hors périmètre C4 |

**Observations critiques C5 :**
- Les fichiers `src/assistant/adapters/http_adapter.py` et `src/assistant/adapters/registry.py` cités dans le cahier des charges **ne sont présents ni sur `origin/main` ni sur `origin/aymane`** (PR #6 n'a mergé que `config.py`, `llm.py`, `tool_contracts.py`, `tool_validation.py` et des `__init__.py` vides).
- **Échelle de scores :** C4 retourne `final_score` sur **`0–100`**, tandis que `frontend/API_CONTRACTS.md` (sur lequel s'est aligné C5) attend `score` sur **`0–1`**.

---

## 11. Compatibilité frontend React

- **Pages C4 intégrées sur `reda` :** [frontend/src/pages/Matching.jsx](file:///c:/Users/redse/Desktop/9raya_mf/s9/PFA/Projet/TalentFlow-/frontend/src/pages/Matching.jsx), [frontend/src/pages/Recommendations.jsx](file:///c:/Users/redse/Desktop/9raya_mf/s9/PFA/Projet/TalentFlow-/frontend/src/pages/Recommendations.jsx), [frontend/src/services/api.js](file:///c:/Users/redse/Desktop/9raya_mf/s9/PFA/Projet/TalentFlow-/frontend/src/services/api.js), [frontend/src/types/matching.d.ts](file:///c:/Users/redse/Desktop/9raya_mf/s9/PFA/Projet/TalentFlow-/frontend/src/types/matching.d.ts).
- **Fusion Git `frontend/src/services/api.js` :** `Auto-merging` **sans conflit** avec `origin/main`.
- **Règles métier respectées :** scores affichés sur `0–100` (sans double ×100), objets `SkillMatchDetail` gérés, `to_verify_skills` distincts de `missing_skills`, expérience inconnue ≠ 0, stages séparés, mode démo clairement étiqueté.
- **Limitation environnementale :** `node`/`npm` absents du PATH Windows (test navigateur non effectué dans cette session).

---

## 12. Compatibilité Docker et déploiement

- **`Dockerfile` backend / frontend :** **absents** du dépôt (seul `postgres:16` est dans `docker-compose.yml`).
- **Dépendances Python :** `requirements.txt` racine (sur `origin/main`) ne contient pas `requirements-search.txt` (`rank-bm25`, `faiss-cpu`, `sentence-transformers`, `transformers`, `torch`). Un déploiement propre doit installer `pip install -r requirements.txt -r requirements-search.txt`.
- **Variables d'environnement :** `TALENTFLOW_MATCHING_CACHE_DIR` utilisée par C4 mais **pas encore documentée** dans `.env.example`. `DATABASE_URL` requise.
- **Artefacts requis au démarrage :**
  - `data/processed/resumes/candidates_enriched.json` (à générer via `python -m src.cv_analysis.export` après `dvc repro`).
  - `intfloat/multilingual-e5-base` (téléchargé dans le cache Hugging Face, révision `d128750597153bb5987e10b1c3493a34e5a4502a`, ~1,08 GB).
  - `models/matching_cache/` (généré automatiquement au premier appel, ~8 MB, gitignoré).
- **Compatibilité Windows / Linux :** le code C4 est 100 % portable (`pathlib.Path`, encodage UTF-8 explicite), mais sur le poste Windows actuel **Code Integrity** bloque les DLL natives `spacy` et `psycopg_binary` — le déploiement serveur recommandé est **Linux / Docker**.

---

## 13. Problèmes bloquants (avant merge final)

1. **`[BLOQUANT — Git]` Conflit dans `backend/main.py` et `backend/routers/__init__.py` :**
   - `git merge-tree` signale un conflit sur `backend/main.py` (routers C1 vs C4) et un `add/add` trivial sur `backend/routers/__init__.py`.
2. **`[BLOQUANT — Contrat C5 / API_CONTRACTS.md]` Incompatibilité HTTP `match_candidate` et `recommend_candidates` :**
   - C5 (`origin/main:src/assistant/tool_contracts.py`) attend `POST /api/matching` (`{candidate_id, job_id}`) et `GET /api/recommendations/{job_id}?limit={top_k}`.
   - C4 expose `POST /api/matching/compare` (`{candidate, job}`) et `GET /api/recommendations/{job_id}?top_k={top_k}` (scores `0..100`).
3. **`[BLOQUANT — Déploiement]` Dépendances unifiées non référencées dans `requirements.txt` :**
   - Installer uniquement `requirements.txt` sur un conteneur vierge ne permet pas d'importer `src.search` (C2 E5).

---

## 14. Problèmes non bloquants

1. **`src/matching/skills_matcher.py` — Profil totalement vide sans origine `c3_enriched` :** `CandidateProfile(candidate_id="cand_00000")` renvoie `cand_source="none"` et classe les compétences du poste dans `missing_skills` au lieu de `to_verify_skills` (`task-460`).
2. **`backend/routers/matching.py:55` — Lookup linéaire `GET /api/matching/candidates/{id}` :** charge les 2 647 profils C3 (cachés en mémoire après 1er appel) et parcourt linéairement. Acceptable aujourd'hui (~0,4 s froid), facilement indexable en dict.
3. **`src/matching/esco_repository.py` — Bruit d'extraction texte sur `job_offers` :** des termes génériques (`morality`, `lead others`) peuvent être extraits des descriptions brutes d'offres sans liste structurée, favorisant parfois des profils généralistes.
4. **`origin/main` — Authentification absente :** aucun middleware JWT/auth sur l'API FastAPI (problème collectif à traiter avant exposition publique).
5. **`.env.example` :** `TALENTFLOW_MATCHING_CACHE_DIR`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` non encore listées.
6. **Fichiers non suivis locaux dans le working tree de `reda` :** copies locales de `src/search/`, `src/cv_analysis/`, `docs/search/`, `docs/cv_analysis/`, `models/cv_analysis/`, `requirements-search.txt` (déjà mergés dans `origin/main` — à nettoyer avant checkout/merge).
7. **Évaluation empirique :** absence de labels humains annotés (aucun NDCG@K / Precision@K / Recall@K réel rapporté).

---

## 15. Corrections minimales recommandées (en attente de votre accord)

1. **Résoudre les 2 conflits Git** sur une branche d'intégration `integration/reda-validation` créée depuis `origin/main` : conserver tous les routers dans `backend/main.py` (`jobs`, `tracking`, `interviews`, `matching`, `recommendations` + optionnellement `search` et `cv_analysis` avec l'accord de C1/C2/C3).
2. **Ajouter 2 alias rétrocompatibles légers** dans `backend/routers/matching.py` et `backend/routers/recommendations.py` (sans casser les routes existantes ni modifier les algorithmes) :
   - `POST /api/matching` acceptant `{candidate_id, job_id}` → charge les profils réels → appelle `match_candidate()` → renvoie le contrat attendu par C5 (`score` normalisé `0..1`, `matched_skills: list[str]`, `missing_skills`, `to_verify_skills`, `explanation`).
   - Sur `GET /api/recommendations/{job_id}`, accepter `limit` comme alias optionnel de `top_k`.
3. **Corriger le cas `cand_source == "none"`** dans `src/matching/skills_matcher.py` pour classer les compétences en `to_verify_skills` (et non `missing_skills`) lorsque le profil candidat n'a aucune donnée.
4. **Documenter `TALENTFLOW_MATCHING_CACHE_DIR`** dans `.env.example` et la commande `pip install -r requirements.txt -r requirements-search.txt` dans la doc de déploiement.
5. **Nettoyer les fichiers non suivis C2/C3** du working tree local avant merge (puisqu'ils sont déjà dans `origin/main`).
6. **Débloquer avec Aymane (C5)** le dépôt effectif de `src/assistant/adapters/http_adapter.py` et `registry.py` s'ils existent sur un autre environnement.

---

## 16. Fichiers à commiter et à exclure

- **Déjà commités dans `reda` (`57f8b85`, 35 fichiers) :** `backend/main.py`, `backend/routers/{__init__,matching,recommendations}.py`, `src/matching/*.py` + `README.md`, `src/recommendation/*.py` + `README.md`, `frontend/src/services/api.js`, `frontend/src/pages/{Matching,Recommendations}.jsx`, `frontend/src/types/matching.d.ts`, `models/matching_cache/.gitignore`, `docs/matching_benchmark_report.md`, `tests/test_*.py` (8 fichiers).
- **Livrables générés par cet audit (non commités, en attente de validation) :**
  - `reports/c4/C4_PRE_MERGE_AUDIT_REPORT.md`
  - `reports/c4/C4_INTEGRATION_CONTRACTS.json`
- **À EXCLURE impérativement :** `.env`, `models/matching_cache/*.npy`, `models/matching_cache/*.json`, `data/processed/resumes/candidates_enriched.json`, `data/raw/`, `data/processed/`, caches `__pycache__/` / `.pytest_cache/`, et les copies locales non suivies de `src/search/` / `src/cv_analysis/` déjà présentes dans `origin/main`.

---

## 17. Références & preuves

- Contrats JSON détaillés et exemples anonymisés : [`reports/c4/C4_INTEGRATION_CONTRACTS.json`](C4_INTEGRATION_CONTRACTS.json)
- Rapport de benchmark réel (52 940 paires) : [`docs/matching_benchmark_report.md`](../../docs/matching_benchmark_report.md)
- Documentation Module 4 : [`src/matching/README.md`](../../src/matching/README.md)
- Documentation Module 5 : [`src/recommendation/README.md`](../../src/recommendation/README.md)
