# TalentFlow AI — Rapport d'intégration C4 (Reda) & C1 (Saad) dans C5 (Aymane)

> **Date** : 1er janvier 2027  
> **Branche d'intégration** : `integration/c5-final` (`9282665`, sans modification de `main` ni des branches des camarades)  
> **Modèle LLM obligatoire** : `llama3.1:8b` (Q4_K_M, Ollama CPU local)  
> **Responsable** : Aymane (C5 — Modules 7 & 9 + Audio/OCR)

---

## 1. Audit Git et récupération du travail de l'équipe

| Membre | Modules | Branche source | Commit exact | Statut d'intégration |
| --- | --- | --- | --- | --- |
| **Saad (C1)** | M1 (Offres CRUD), M6 (Entretiens IA), M8 (Suivi) | `origin/main` (PR #5) | `8526a27` / `efd58d9` | Fusionné dans `integration/c5-final` (`fc79e59`) |
| **Bilal (C2)** | M2 (Recherche hybride BM25 + E5 + FAISS) | `origin/bilal` (PR #3) | `6b87c86` | Fusionné dans `integration/c5-final` (`fc79e59`) |
| **Yassir (C3)** | M3 (Analyse CV ESCO + correctifs négations) | `origin/yassir` (PR #4) | `39b0882` | Fusionné dans `integration/c5-final` (`fc79e59`) |
| **Reda (C4)** | M4 (Matching), M5 (Recommandations) | `origin/reda` | `da5a7d2` | Fusionné dans `integration/c5-final` (`9282665`) |
| **Aymane (C5)** | M7 (Assistant LangGraph), M9 (MLOps), Audio/OCR | `aymane` + snapshot local | `0a682f0` | Base de `integration/c5-final` |

> **Clarification officielle confirmée** : les Modules 6 (entretiens IA) et 8 (suivi du recrutement) relèvent de **Saad (C1)** et sont déjà mergés dans `origin/main`. Reda (C4) a livré les Modules 4 (Matching) et 5 (Recommandations) avec alias de compatibilité C5.

**Sauvegarde hors Git préalable** : réalisée dans le répertoire scratch hors dépôt avant création de `integration/c5-final`.

---

## 2. Audit technique de Reda (C4)

- **Module 4 (`src/matching/`, `backend/routers/matching.py`)** :
  - Algorithme `provisional-v1` : `0.40 * sémantique (E5 partagé Bilal + cache persistant) + 0.30 * compétences (ESCO 2 passes) + 0.20 * expérience + 0.10 * exigences obligatoires`.
  - Séparation stricte `missing_skills` vs `to_verify_skills`. Zéro donnée inventée, zéro secret, zéro chemin absolu.
  - Endpoints : `POST /api/matching` (alias C5), `POST /api/matching/compare`, `GET /api/matching/jobs/{job_id}`, `GET /api/matching/candidates/{id}`.
- **Module 5 (`src/recommendation/`, `backend/routers/recommendations.py`)** :
  - Réutilise `MatchingEngine` (zéro formule dupliquée), tri déterministe, pool réel PostgreSQL + C3 (`candidates_enriched.json`).
  - Endpoint : `GET /api/recommendations/{job_id}?limit={top_k}` (alias C5 de `top_k`).
- **Prérequis locaux appliqués** :
  - Migrations additives Saad `001`–`003` exécutées sans perte de données (**11 tables PostgreSQL actives**).
  - Export C3 exécuté (`python -m src.cv_analysis.export`) : **2 647 profils, 2 422 durées connues**, `version c3-rules-5+f7303d1580a2`.

---

## 3. Matrice de compatibilité et corrections C5

| # | Outil C5 (`tool_contracts.py`) | Route réelle | Méthode | Statut registre OpenAPI | Correction C5 effectuée |
| --- | --- | --- | --- | --- | --- |
| 1 | `get_job` | PostgreSQL `job_offers` | SQL paramétré | **`connected`** | Aucune |
| 2 | `list_jobs` | PostgreSQL `job_offers` | SQL paramétré | **`connected`** | Aucune |
| 3 | `search_candidates` | `/api/search` (Bilal) | `POST` | **`connected`** | Aucune (note : reconstruction FAISS requise après `6b87c86`) |
| 4 | `analyze_cv` | `/api/candidates/{id}/analysis` (Yassir) | `GET` | **`connected`** | Aucune |
| 5 | `match_candidate` | `/api/matching` (Reda) | `POST` | **`connected`** | Timeout HTTP relevé à `120 s` (chargement froid E5/ESCO CPU) |
| 6 | `recommend_candidates` | `/api/recommendations/{job_id}` (Reda) | `GET` | **`connected`** | Timeout HTTP relevé à `180 s` (scoring 2 647 profils CPU) |
| 7 | `generate_interview` | `/api/interviews/generate` (Saad) | `POST` | **`connected`** | Mapping `number_of_questions` -> `question_count` ∈ `{5, 10, 15}` + `interview_type="technical"` + `language="fr"` + timeout `120 s` |
| 8 | `get_recruitment_status` | `/api/tracking` (Saad) | `GET` | **`connected`** | Aucune |

**Résultat `create_default_registry().list_statuses()`** : **8/8 outils `connected`** automatiquement via sonde OpenAPI.

---

## 4. Conflits Git résolus sur `integration/c5-final`

- [backend/main.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/main.py) : enregistrement propre des **8 routeurs** (`jobs`, `tracking`, `interviews`, `search`, `cv_analysis`, `matching`, `recommendations`, `assistant`) + CORS.
- [frontend/src/services/api.js](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/services/api.js) : conservation conjointe des fonctions CRUD/entretiens/tracking de Saad et des 4 fonctions C5 (`askHrAssistant`, `fetchAssistantHealth`, `transcribeAssistantAudio`, `extractAssistantImageText`).
- [.env.example](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/.env.example) : unification `LLM_MODEL=llama3.1:8b` (aligné sur le modèle unique choisi par l'équipe C5, au lieu de `qwen2.5:7b` présent côté Saad) + variables cache E5 de Reda.
- [backend/routers/__init__.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/routers/__init__.py) : docstring unifiée.

---

## 5. Résultats réels des vérifications live (données réelles, 0 simulation)

| Outil / Scénario | Statut réel | Latence mesurée | Preuve / Remarque honnête |
| --- | --- | --- | --- |
| `list_jobs` (PostgreSQL) | **`ok`** | **`0,022 s`** | `total = 849` offres |
| `get_job` (`job_00001`) | **`ok`** | **`0,014 s`** | `Sales Specialist` |
| `analyze_cv` (`cand_02590`, Yassir) | **`success`** | **`9,122 s`** (froid) | `15` compétences extraites |
| `get_recruitment_status` (`job_00001`, Saad) | **`success`** | **`16,037 s`** (froid) | `total_applications = 0` (table `applications` vide) |
| `match_candidate` (`cand_02590` × `job_00001`, Reda) | **`200 OK`** | **`85,4 s`** (froid E5+ESCO) | `score: 0.457` (`final_score_100: 45.7`), `semantic_cosine_raw: 0.78888`, match ESCO `MySQL` ↔ `service-oriented modelling` |
| `search_candidates` (Bilal `6b87c86`) | `HTTP 503` (index obsolète) | `6,805 s` | Le commit `6b87c86` a modifié la formule SHA-256 de `dataset_fingerprint()` (`36bbea67...` -> `5d25a7ad...`, toujours `2 647` candidats). Reconstruction requise via `python -m scripts.search.build_index` (~45 min CPU) — **aucun hash falsifié** |
| `recommend_candidates` (Reda) | Timeout `30 s` initial | — | Timeout porté à `180 s` dans `http_adapter.py` pour absorber le scoring des 2 647 profils sur CPU |
| `generate_interview` (Saad) | `HTTP 504` à `121,62 s` | `121,62 s` | Défaut `LLM_TIMEOUT_SECONDS=120` côté Saad trop court pour une génération JSON complète sur Intel i5 CPU en charge concurrente ; porter `LLM_TIMEOUT_SECONDS=240` en env |
| Agent `S1_greeting` | **`completed`** | **`0,097 s`** | Fast-path déterministe, `0` inférence |
| Agent `S2_list_jobs` | **`completed`** | `137,147 s` | `list_jobs`, `10` sources PostgreSQL |

---

## 6. Fiches d'action rapides pour les camarades

1. **Bilal (C2)** : confirmer si la nouvelle formule SHA-256 (`5d25a7ad...`) dans `6b87c86` est définitive ; chaque membre devra reconstruire `models/search/faiss.index` une fois après pull (ou partager l'artefact via DVC/volume Docker).
2. **Saad (C1)** : relever `LLM_TIMEOUT_SECONDS` par défaut de `120` à `240` dans `.env.example` et aligner `LLM_MODEL=llama3.1:8b` pour éviter de télécharger un second modèle (`qwen2.5:7b`).
3. **Reda (C4)** : pré-calculer / persister le cache d'embeddings `models/matching_cache/` dans le volume Docker afin que `recommend_candidates` et `match_candidate` répondent rapidement sans recalculer E5 à chaque démarrage.
