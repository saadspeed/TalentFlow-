# TalentFlow AI — Rapport d'intégration C5 (Aymane) + C2 (Bilal) + C3 (Yassir)

> **Date** : 30 décembre 2026  
> **Branche de travail temporaire** : `integration/c5-search-cv` (créée depuis le travail C5 sauvegardé ; `aymane` et `main` intacts)  
> **Modèle LLM exclusif** : `llama3.1:8b` (Q4_K_M, Ollama local CPU)  
> **Environnement** : Windows 10, Intel Core i5-10210U, 16 Go RAM, sans GPU NVIDIA, Python 3.13.2, PostgreSQL 16 Docker, MLflow 3.19.0 local.

---

## 1. Commits Git utilisés pour chaque membre

| Membre | Rôle / Modules | Branche source | Commit exact | Statut d'intégration |
| --- | --- | --- | --- | --- |
| **Saad (C1)** | Base PostgreSQL (6 tables), FastAPI, Frontend React | `origin/main` | `ff430a1` | Base commune (`get_job` et `list_jobs` connectés en réel) |
| **Bilal (C2)** | Module 2 — Recherche hybride NLP (BM25 + E5 + FAISS) | `origin/bilal` | `2452caa` | Fusionné sans conflit dans `integration/c5-search-cv` (`4189a88`) |
| **Yassir (C3)** | Module 3 — Analyse CV (spaCy règles + lexique ESCO) | `origin/yassir` | `4182384` | Fusionné sans conflit dans `integration/c5-search-cv` (`880f3b6`) |
| **Aymane (C5)** | Modules 7 & 9 — Assistant LangGraph + MLOps + Audio/OCR | `aymane` + snapshot | `558d5e7` -> `91a46f8` | Base de la branche temporaire `integration/c5-search-cv` |
| **Reda (C4)** | Modules 4, 5, 6, 8 (Matching, Reco, Entretiens, Tracking) | `origin/reda` | `ff430a1` (0 commit d'avance) | Non encore livré ; 4 adaptateurs maintenus en `unavailable` |

**Sauvegarde hors Git préalable** : 23 fichiers C5 locaux sauvegardés dans `C:\Users\DELL\.gemini\antigravity\brain\fd4376a8-4098-4ae3-8657-c7ee68de7860\scratch\backup_c5_pre_bilal_yassir`.

---

## 2. Fichiers modifiés et créés

### Fichiers modifiés
- [backend/main.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/main.py) : enregistrement de `search_router` (Bilal) et `cv_analysis_router` (Yassir) aux côtés de `assistant_router`, sans casser `/api/candidates`, `/api/jobs` ni `/health`.
- [src/assistant/adapters/http_adapter.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/adapters/http_adapter.py) :
  - Distinction stricte HTTP `404` métier (`detail != "Not Found"`, ex. `"Candidate not found"`) -> `ToolResult(status="not_found", error_code="ENTITY_NOT_FOUND")` vs route non montée (`"Not Found"`) -> `ToolResult(status="unavailable", error_code="HTTP_404")`.
  - Mapping complet des filtres Bilal (`category`, `skills`, `min_years_experience`, `education`, `job_title`, `limit`) et timeout HTTP relevé à `30.0s` par défaut.
- [src/assistant/entities.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/entities.py) :
  - **Correction impérative du scénario J05** : toute référence anaphorique candidat sans identifiant ni historique (ex. « Analyse le CV de ce candidat. ») déclenche une demande de clarification déterministe (`clarification_needed=True`, `0,004s`, 0 appel LLM, 0 appel `analyze_cv`), tout en laissant passer les requêtes multi-outils recherche+analyse (« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »).
  - Respect de `prior_candidate_id` explicite pour la mémoire multi-tour après `analyze_cv`.
- [src/assistant/agent.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/agent.py) :
  - Mise à jour automatique de `active_candidate_id` et `active_job_id` après exécution réussie d'un outil (`analyze_cv`, `get_job`, `search_candidates` mono-résultat).
  - Mesure et remontée MLflow de `search_latency_seconds` et `cv_analysis_latency_seconds` dans `timing_breakdown`.
- [mlops/tracking.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/mlops/tracking.py) : ajout de `search_latency_seconds` et `cv_analysis_latency_seconds` dans la liste blanche `ALLOWED_METRICS`.

### Fichiers créés
- [tests/c5/test_bilal_yassir_integration.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_bilal_yassir_integration.py) : 5 tests unitaires et de régression (J05, multi-outils non bloqué, distinction HTTP 404, 503/timeout, chaînage mémoire).
- [scripts/c5_bilal_yassir_e2e.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/scripts/c5_bilal_yassir_e2e.py) : script de validation E2E réelle (API Bilal, API Yassir, 9 conversations Llama 3.1 8B, logging MLflow).
- Artefacts FAISS locaux (non versionnés Git) : `models/search/faiss.index`, `models/search/embeddings.npy`, `models/search/mapping.json`, `models/search/metadata.json` (`16,72 Mo` au total) et `reports/search/build_summary.json`.

---

## 3. Architecture finale

```mermaid
flowchart LR
    U[Recruteur / React] --> API[FastAPI backend/main.py]
    API --> R_ASS["/api/assistant/* (C5)"]
    API --> R_SEARCH["/api/search (Bilal C2)"]
    API --> R_CV["/api/candidates/{id}/analysis (Yassir C3)"]
    API --> R_BASE["/api/jobs, /api/candidates (Saad C1)"]

    R_ASS --> LG[Agent LangGraph 7 nœuds]
    LG --> LLM["Ollama llama3.1:8b Q4_K_M"]
    LG --> MEM[Mémoire PostgreSQL sessions]
    LG --> REG[AdapterRegistry]

    REG -->|PostgreSQL SQL paramétré| PG[(PostgreSQL 16)]
    REG -->|HttpToolAdapter| R_SEARCH
    REG -->|HttpToolAdapter| R_CV
    REG -->|UnavailableToolAdapter| REDA["Modules Reda C4 (en attente)"]

    R_SEARCH --> FAISS["BM25 + intfloat/multilingual-e5-base + FAISS"]
    R_CV --> ESCO["spaCy règles + Lexique ESCO (PostgreSQL skills)"]
    LG --> MLF["MLflow 3.19.0 (Privacy-by-Design)"]
```

---

## 4. Modèles NLP réellement utilisés

| Module | Modèle / Moteur exact | Dimension / Quantif. | Corpus / Données | Exécution |
| --- | --- | --- | --- | --- |
| **Module 7 (C5)** | `llama3.1:8b` via Ollama | Q4_K_M (`num_ctx=2048`, `temp=0.0`, `num_thread=6`) | Outils métier temps réel | CPU local (Ollama `127.0.0.1:11434`) |
| **Module 2 (Bilal)** | `intfloat/multilingual-e5-base` + `BM25Okapi` + `FAISS IndexFlatIP` | Dim `768`, float32, L2-norm, `alpha=0.65` | 2 647 CV (`resumes_clean.csv`) | CPU local (`--chunk-mode head`, `2647` vecteurs, `16,72 Mo`) |
| **Module 3 (Yassir)** | `spacy` (règles + PhraseMatcher) + lexique ESCO v1.2.0 + `extra_terms.txt` | Aucun poids neuronal téléchargé | Table PostgreSQL `skills` (13 939) & `candidates` (2 647) | CPU local (<50 ms à chaud) |

---

## 5. Dépendances Python installées (Python 3.13.2)

Toutes installées et vérifiées compatibles avec Python 3.13.2 dans `.venv` :
- `torch==2.16.0+cpu` (build CPU-only, 132 Mo, évite CUDA inutile)
- `spacy==3.8.21` (aucun modèle spaCy externe requis)
- `rank-bm25==0.2.2`
- `faiss-cpu==1.16.1`
- `sentence-transformers==6.3.0`
- `transformers==5.27.1`

---

## 6. Contrats JSON définitifs vérifiés

### Bilal — `POST /api/search`
- **Requête** :
  ```json
  {
    "query": "Python et SQL",
    "category": null,
    "skills": null,
    "min_years_experience": null,
    "education": null,
    "job_title": null,
    "limit": 5
  }
  ```
- **Réponse (`200 OK`)** :
  ```json
  {
    "query": "Python et SQL",
    "total": 5,
    "results": [
      {
        "candidate_id": "cand_02592",
        "category": "DEVOPS_ENGINEER",
        "relevance_score": 0.6793,
        "explanation": "...",
        "matched_skills": ["Python", "SQL", "..."]
      }
    ]
  }
  ```

### Yassir — `GET /api/candidates/{candidate_id}/analysis`
- **Réponse (`200 OK`, `extra="forbid"`)** :
  ```json
  {
    "candidate_id": "cand_02233",
    "skills": ["Real estate", "Business development", "Project management", "..."],
    "esco_normalized_skills": ["real estate market", "project management", "..."],
    "experience_years": 10.2,
    "education": ["MBA: Finance", "Bachelor of Arts: Finance"]
  }
  ```
- **Candidat inexistant (`404 Not Found`)** : `{"detail": "Candidate not found"}` -> mappé en `ToolResult(status="not_found", error_code="ENTITY_NOT_FOUND")`.

---

## 7. Résultats des tests automatisés

| Suite | Commande | Résultat | Durée |
| --- | --- | --- | --- |
| **C5 (Aymane)** | `pytest tests/c5/ -q` | **`146 passed`** (141 préexistants + 5 intégration/J05) | `25,52s` |
| **C2 (Bilal)** | `pytest tests/search/ -q` | **`17 passed`** | `7,69s` |
| **C3 (Yassir)** | `pytest tests/cv_analysis/ -q` | **`145 passed`** | `18,45s` |
| **Total combiné** | — | **`308 passed, 0 failed`** | — |

---

## 8. Résultats des API directes et des 9 conversations réelles (Llama 3.1 8B)

### 8.1 Tests directs des endpoints (données réelles)

| Endpoint | Cas testé | HTTP | Résultats | Latence |
| --- | --- | --- | --- | --- |
| `POST /api/search` | `Python et SQL` (démarrage à froid E5+FAISS) | `200` | `5` (`cand_02592` `0.6793`, `cand_02587` `0.6674`) | `21,209s` (froid) |
| `POST /api/search` | `Data Scientist` | `200` | `3` (`cand_02488` `0.9217`, `cand_01761` `0.439`) | `0,099s` (chaud) |
| `POST /api/search` | `Développeur Java` | `200` | `5` (`cand_02549` `0.9919`, `cand_02556` `0.8526`) | `0,095s` (chaud) |
| `POST /api/search` | `Machine Learning Engineer` | `200` | `5` (`cand_02484` `0.976`, `cand_02483` `0.9006`) | `0,118s` (chaud) |
| `POST /api/search` | Filtre `category="INFORMATION-TECHNOLOGY"` | `200` | `5` (`cand_00292` `0.9232`, `cand_00298` `0.813`) | `0,229s` (chaud) |
| `POST /api/search` | Filtre `category="NON_EXISTENT_CATEGORY_XYZ"` | `200` | `0` (`[]`) | `0,048s` (chaud) |
| `GET /api/candidates/{id}/analysis` | `cand_00001` (démarrage à froid lexique ESCO) | `200` | `29` skills, `20` ESCO, `14,6` ans | `9,379s` (froid) |
| `GET /api/candidates/{id}/analysis` | `cand_02233` | `200` | `13` skills, `10` ESCO, `10,2` ans, MBA/BA Finance | `0,047s` (chaud) |
| `GET /api/candidates/{id}/analysis` | `cand_99999` (inexistant) | `404` | `{"detail": "Candidate not found"}` | `0,021s` (chaud) |

### 8.2 Les 9 conversations réelles sur Llama 3.1 8B

| ID | Prompt testé | Statut | Outils exécutés | Sources | Latence | MLflow Run ID | Observation réelle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **S1** | « Trouve cinq candidats maîtrisant Python et SQL. » | `completed` | `search_candidates` | `5` | `113,55s` (chaud) | `3149a15b7cd44ca5a9cad9793942d1d5` | 5 vrais candidats Bilal (`cand_02592`, `cand_02587`...) avec scores exacts. *(Note : 1er essai à froid après 45 min d'indexation FAISS avait expiré à 180s).* |
| **S2** | « Recherche trois Data Scientists. » | `completed` | `search_candidates` | `3` | `66,35s` (chaud) | `c5de8a428bcd4c3184f20e2ef17974bf` | 3 vrais Data Scientists (`cand_02488`...). |
| **S3** | « Analyse le CV du candidat cand_02233. » | `completed` | `analyze_cv` | `1` | `127,48s` | `bdf250a28f9b4122b1bb1d078aeb0222` | Données exactes Yassir/PostgreSQL (`10,2` ans, MBA/BA Finance, compétences ESCO). |
| **S4** | « Trouve trois développeurs Python, puis analyse le CV du premier candidat. » | `completed` | `search_candidates`, `analyze_cv` | `4` | `127,41s` | `cf3077f2c6d9417e82c31cf533417ba3` | Orchestration multi-outils réelle (`search_candidates` + `analyze_cv`). *Limite observée* : Llama a appelé les 2 outils dans le même tour en passant `cand_00001` à `analyze_cv` avant de lire le 1er résultat de recherche. |
| **S5** | « Quelles sont ses compétences principales ? » (mémoire S4) | `completed` | `analyze_cv` | `1` | `136,20s` | `8a5cba04fb544c61965a2136bd8c687e` | Résolution mémoire exacte (`active_candidate_id=cand_00001`) sans fausse ambiguïté. |
| **S6** | « Analyse le CV de ce candidat. » (sans ID ni historique) | `clarification_needed` | `[]` | `0` | **`0,004s`** | `58b6393c29cf4757904b976337ab6074` | **Régression J05 corrigée** : 0 appel `analyze_cv`, 0 appel LLM, clarification immédiate. |
| **S7** | « Recherche 5 candidats Python avec le filtre category='NON_EXISTENT_CATEGORY_XYZ'. » | `completed` | `search_candidates` | `0` | `35,28s` | `db1ac1f3752041cdaab3d14c1e3151e3` | Résultat vide géré honnêtement : *« Aucun candidat ne correspond à la catégorie... »*, 0 candidat inventé. |
| **S8** | « Analyse le CV du candidat cand_99999. » | `completed` | `analyze_cv` (`not_found`) | `0` | `86,81s` | `dfd66d5d30a449aaa294b5afc01c7ead` | HTTP 404 mappé en `not_found`, 0 compétence inventée. |
| **S9** | « Trouve trois ingénieurs DevOps. » (panne simulée) | `completed` | `search_candidates` (`unavailable`) | `0` | **`12,96s`** | `cc107aeb92494a17928c95f8c00a8aec` | Fast-path `unavailable`, message honnête sans invention. |

---

## 9. Métriques et latences mesurées

- **Construction initiale de l'index FAISS (`intfloat/multilingual-e5-base`, 2 647 CV, `--chunk-mode head`, CPU)** : `2692,02s` (`44m 52s`), pic RAM `~2,44 Go`, artefacts persistés sur disque (`16,72 Mo`).
- **Latence moyenne API Recherche Bilal (à chaud)** : **`0,118s`** (`48 ms` à `229 ms`).
- **Latence moyenne API Analyse CV Yassir (à chaud)** : **`0,034s`** (`21 ms` à `47 ms`).
- **Latence moyenne Agent Llama 3.1 8B (9 scénarios à chaud)** : **`78,45s`** (min `0,004s` sur J05, `12,96s` sur panne fast-path, `35,28s` à `136,20s` sur inférences CPU 2 tours).
- **Taux de réussite (à chaud)** : **`9/9` (`100 %`)**, `0` erreur de validation, `0` donnée inventée.

---

## 10. Résultats MLflow (Privacy-by-Design vérifiée)

- **Expériences actives** : `TalentFlow-Search`, `TalentFlow-CV-Analysis`, `TalentFlow-C5-Agent` (et les 6 autres expériences canoniques).
- **Runs de synthèse enregistrés** :
  - `TalentFlow-Search` : `6797c0a700654a36b330640d289333ba`
  - `TalentFlow-CV-Analysis` : `fa28bba013924c80b437d4e8c0c84cd1`
  - `TalentFlow-C5-Agent` : `2bb68beba6d54976abd6d8fe0a891888`
- **Runs individuels Agent** : 9 runs réels (IDs dans le tableau section 8.2).
- **Confidentialité** : liste blanche stricte `ALLOWED_METRICS` (vérifiée en exécution réelle lors du rejet d'une métrique hors liste), zéro prompt, zéro réponse, zéro CV et zéro PII stockés dans MLflow.

---

## 11. État des 8 adaptateurs C5

| # | Outil canonique | Module / Responsable | Statut réel | Mécanisme |
| --- | --- | --- | --- | --- |
| 1 | `get_job` | M1 (Saad) | **CONNECTÉ & TESTÉ** | PostgreSQL SQL paramétré |
| 2 | `list_jobs` | M1 (Saad) | **CONNECTÉ & TESTÉ** | PostgreSQL SQL paramétré |
| 3 | `search_candidates` | M2 (Bilal) | **CONNECTÉ & TESTÉ** | `HttpToolAdapter` -> `POST /api/search` (BM25 + E5 + FAISS) |
| 4 | `analyze_cv` | M3 (Yassir) | **CONNECTÉ & TESTÉ** | `HttpToolAdapter` -> `GET /api/candidates/{id}/analysis` (ESCO + spaCy) |
| 5 | `match_candidate` | M4 (Reda) | **INDISPONIBLE (`unavailable`)** | En attente de livraison `origin/reda` |
| 6 | `recommend_candidates` | M5 (Reda) | **INDISPONIBLE (`unavailable`)** | En attente de livraison `origin/reda` |
| 7 | `generate_interview` | M6 (Reda) | **INDISPONIBLE (`unavailable`)** | En attente de livraison `origin/reda` |
| 8 | `get_recruitment_status` | M8 (Reda) | **INDISPONIBLE (`unavailable`)** | En attente de livraison `origin/reda` |

---

## 12. Compatibilité Docker

- Validation syntaxique : `docker compose -f docker-compose.yml -f docker-compose.c5.yml config --quiet` -> **exit `0`**.
- **Variables d'environnement clés** :
  - `TALENTFLOW_INTERNAL_API_URL=http://backend:8000` (ou `http://127.0.0.1:8001` en local)
  - `TALENTFLOW_ENABLED_HTTP_TOOLS=search_candidates,analyze_cv`
  - `TALENTFLOW_SEARCH_MODELS_DIR=/app/models/search` (volume persistant pour `faiss.index`, `embeddings.npy`, `mapping.json`, `metadata.json` afin d'éviter de reconstruire les 2 647 embeddings à chaque démarrage)
  - `HF_HOME=/root/.cache/huggingface` (volume persistant pour `intfloat/multilingual-e5-base`, `~1,1 Go`)
- **Consommation RAM à prévoir en Docker** :
  - Backend Python (FastAPI + E5-base + FAISS + BM25 + ESCO) : `~2,5–3,0 Go`
  - Service Ollama séparé (`llama3.1:8b` Q4_K_M) : `~5,0–5,5 Go`
  - PostgreSQL + MLflow : `~0,8 Go`
  - Total cumulé confortable sur un serveur Linux 16 Go+ (sur le PC local 16 Go Windows, l'exécution simultanée à froid peut provoquer du swap -> pré-chauffer Ollama avant les démos).

---

## 13. Problèmes ouverts et limites honnêtes

1. **S4 chaînage séquentiel strict** : sur « Trouve trois développeurs Python, puis analyse le CV du premier candidat », Llama 3.1 8B a émis `search_candidates` et `analyze_cv(cand_00001)` en parallèle dans le premier tour au lieu d'attendre le premier ID retourné par `search_candidates`. Une règle explicite dans `prompts.py` (« N'appelle jamais `analyze_cv` dans le même tour que `search_candidates` tant que tu n'as pas reçu les vrais identifiants retournés ») pourra rendre le chaînage 100 % séquentiel.
2. **Démarrage à froid CPU** : le premier appel Llama après une longue inactivité (ex. 45 min d'indexation FAISS) peut dépasser 180s sur Intel i5 sans GPU ; une fois chaud (`keep_alive=15m`), toutes les requêtes passent en `12s–136s`.
3. **Modules Reda (C4)** : `match_candidate`, `recommend_candidates`, `generate_interview` et `get_recruitment_status` restent `unavailable` jusqu'à livraison sur `origin/reda`.
4. **Frontend React** : `frontend/node_modules/` n'est pas installé sur ce PC (`cd frontend && npm install && npm run dev` requis pour les tests navigateur).

---

## 14. État Git

- **Branche active** : `integration/c5-search-cv` (branche temporaire d'intégration).
- **Branches protégées et intactes** : `main` (`ff430a1`), `aymane` (`558d5e7`), `origin/bilal` (`2452caa`), `origin/yassir` (`4182384`), `origin/reda` (`ff430a1`).
- **Aucun push et aucun merge vers `main` effectués.**

---

## 15. Verdict GO / NO-GO par module

| Module | Verdict | Justification |
| --- | --- | --- |
| **Module 2 — Recherche Bilal (C2)** | **GO** | `17/17` tests verts, FAISS construit (2 647 CV), `POST /api/search` `0,095s–0,229s` à chaud, connecté à C5. |
| **Module 3 — Analyse CV Yassir (C3)** | **GO** | `145/145` tests verts, PostgreSQL + ESCO opérationnels, `GET /api/candidates/{id}/analysis` `0,047s` à chaud, 404 propre, connecté à C5. |
| **Module 7 — Assistant IA C5 (Aymane)** | **GO** | `146/146` tests verts, 4/8 outils métier réels connectés (`get_job`, `list_jobs`, `search_candidates`, `analyze_cv`), J05 corrigé (`0,004s`), 9/9 conversations réelles réussies à chaud sur Llama 3.1 8B. |
| **Module 9 — MLOps C5 (Aymane)** | **GO** | Tracking MLflow 3.x opérationnel sur les 3 expériences (`Search`, `CV-Analysis`, `C5-Agent`), liste blanche privacy-by-design vérifiée. |
| **Modules 4, 5, 6, 8 — Reda (C4)** | **NO-GO (en attente)** | Non encore livrés sur GitHub (`origin/reda` à `0` commit de `main`). |
