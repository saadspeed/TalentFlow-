# TalentFlow AI — Matrice finale d'acceptation C5 (PASS / FAIL / NOT TESTED)

> **Date** : 1er janvier 2027  
> **Branche** : `integration/c5-final` (base `d7aa2c1`, synchronisée avec `origin/main` `7b490df`)  
> **Modèle LLM** : `llama3.1:8b` (Q4_K_M, Ollama CPU)  
> **MLflow local** : `3.19.0` *(image Docker overlay : `ghcr.io/mlflow/mlflow:v3.1.0` — écart mineur documenté)*

---

## 1. Matrice honnête PASS / FAIL / NOT TESTED

| Domaine / Fonctionnalité | Statut | Preuve exacte |
| --- | --- | --- |
| **Suite C5 `pytest tests/c5/ -q`** | **PASS** | **`195 passed in 58.57s`** (`188` précédents + `7` nouveaux tests `RuntimePerformanceManager`, >2 000 car. OCR, PDF/DOCX/TXT, sécurité) |
| **`tests/test_preprocessing.py` (Saad)** | **PASS** | **`9 passed in 4.68s`** après installation de `ftfy-6.3.1` et `beautifulsoup4-4.15.0` |
| **Hardware-Aware AI (`src/hardware/runtime.py`) & benchmark réel** | **PASS (CPU)** | Reconfiguration live agent + transcriber, `ASSISTANT_ADMIN_TOKEN`, benchmark réel **`0388087e...`** (`ECO` P50 `22.04 s` / `3.95 tok/s`, `BALANCED` P50 `20.88 s` / `P95 36.78 s` / `load 14.80 s`) |
| **Documents PDF/DOCX/TXT/Image & OCR > 2 000 car.** | **PASS** | Contexte séparé (`document_context`), budget tokens dynamique selon `num_ctx`, rejet `.doc`/`.docm`/macros, suivi MLflow sans PII (`TalentFlow-C5-Documents`) |
| **Tool #1 `list_jobs` (Saad / PG)** | **PASS** | `HTTP 200`, `0,091 s` froid / `0,022 s` chaud (`849` offres) |
| **Tool #2 `get_job` (Saad / PG)** | **PASS** | `HTTP 200`, `0,026 s` froid / `0,014 s` chaud (`job_00001` `Sales Specialist`) |
| **Tool #3 `search_candidates` (Bilal C2)** | **PASS** | `HTTP 200`, `14,967 s` froid / **`0,081 s` chaud** (FAISS reconstruit `5d25a7ad...`, `2 647` profils enrichis) |
| **Tool #4 `analyze_cv` (Yassir C3)** | **PASS** | `HTTP 200`, `8,263 s` froid / **`0,047 s` chaud** (`cand_02590`, `15` compétences) |
| **Tool #5 `match_candidate` (Reda C4)** | **PASS** | `HTTP 200`, `85,4 s` froid / **`2,606 s` chaud** (`cand_02590` × `job_00001`, `score: 0.457`) |
| **Tool #6 `recommend_candidates` (Reda C4)** | **PASS** | `HTTP 200`, `530,364 s` froid / **`3,494 s` chaud** (**×148**, Top 3 `cand_00707`, `cand_01042`, `cand_02095`) |
| **Tool #7 `get_recruitment_status` (Saad C1)** | **PASS** | `HTTP 200`, `16,037 s` froid / **`0,037 s` chaud** (`total = 0`) |
| **Tool #8 `generate_interview` (Saad C1 + Ollama)** | **PASS (isolé)** | `status: success`, **`255,623 s`** CPU isolé, **`5` questions JSON validées** (`llama3.1:8b`). Chaîne alignée : **`BALANCED` `300 s < 320 s < 360 s < 450 s`** / **`ECO` `360 s < 380 s < 420 s < 450 s`** |
| **Chaînage séquentiel S4 via LangGraph** | **PASS** | `first_search_id == analyzed_id == "cand_02590"`, 3/3 candidats affichés via `response_formatter.py` |
| **Parcours RH complet en 1 seule session (`S1`→`S8`)** | **NOT TESTED** | Les 8 outils ont été validés en réel individuellement et S4 en multi-outils ; un enchaînement complet 7 étapes en 1 session live CPU (>10 min) n'a pas été exécuté |
| **Image OCR (`PNG`/`JPG`/`JPEG`/`WEBP`)** | **PASS** | Testé en réel dans le navigateur (`sample_cv_ocr.png` -> `1,641 s`, texte modifiable) + tests unitaires WEBP/MIME/413 |
| **Audio STT (`Faster-Whisper`) & TTS (`SpeechSynthesis`)** | **PASS** | Endpoints/tests unitaires vérifiés + bouton `Écouter` vérifié en navigateur (`final_step_30.png`) |
| **Enregistrement live MLflow (`3.19.0`)** | **PASS** | 4 runs frais : `c68353e5...`, `1257967a...`, `135dd6d2...`, `21f7f91e...` (privacy-by-design vérifiée) |
| **Nouveau benchmark `development.json` (70 scénarios) sur `d7aa2c1`** | **NOT TESTED** | Non relancé (durée estimée ~35–55 min CPU) ; empreinte SHA-256 intacte (`95bc56d4...`) |
| **Jeu `test.json` (30 scénarios réservés)** | **NOT TESTED** | Volontairement non exécuté sans autorisation explicite |
| **Validation Docker Compose syntaxique & PostgreSQL** | **PASS** | `docker compose -f docker-compose.yml -f docker-compose.c5.yml -f docker-compose.gpu.yml config --quiet` -> exit `0` ; `talentflow_postgres` healthy |
| **Exécution complète des 5 conteneurs Docker isolés** | **NOT TESTED** | Seul `talentflow_postgres` est lancé localement (téléchargement d'images Ollama/MLflow plusieurs Go soumis à accord) |
| **Frontend `npm run lint` & `npm run build`** | **PASS** | `0` erreur (`3` warnings non bloquants), build **`578 ms`** |
| **Audit `.gitignore` (secrets, `.env`, caches, `mlflow.db`)** | **PASS** | `.env`, `models/search/faiss.index`, `models/matching_cache/*`, `mlflow.db`, `data/processed/*` tous exclus de Git |

---

## 2. Chaîne des timeouts harmonisée par outil

| Couche | Outils rapides (`list_jobs`, `get_job`, `search`, `analyze_cv`, `tracking`) | `match_candidate` | `recommend_candidates` | `generate_interview` |
| --- | --- | --- | --- | --- |
| **Module LLM / Ollama** | `180 s` (`keep_alive=15m`) | — | — | **`300 s`** (`LLM_TIMEOUT_SECONDS`) |
| **Adaptateur HTTP C5** | **`30 s`** | **`120 s`** | **`180 s`** | **`320 s`** (`TALENTFLOW_INTERVIEW_HTTP_TIMEOUT`) |
| **Agent LangGraph (global)** | **`180 s`** | **`180 s`** | **`180 s`** | **`360 s`** (uniquement si intention entretien) |
| **Proxy Vite Frontend** | **`450 s`** | **`450 s`** | **`450 s`** | **`450 s`** (`> ECO 420 s`) |
