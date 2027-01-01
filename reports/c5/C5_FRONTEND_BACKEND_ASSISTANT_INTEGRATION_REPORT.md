# TalentFlow AI — Rapport d'intégration Frontend React & Backend Assistant IA (C5)

> **Date** : 30 décembre 2026  
> **Branche** : `integration/c5-search-cv`  
> **Responsable** : Aymane (C5 — Modules 7 & 9)  
> **Stack vérifiée** : React 19 + Vite 8 (`http://localhost:5173`) -> FastAPI (`http://127.0.0.1:8001`) -> LangGraph -> Ollama (`llama3.1:8b`) + PostgreSQL 16 Docker + Bilal (C2) + Yassir (C3)

---

## 1. Diagnostic initial

Sur `http://localhost:5173/assistant`, l'interface affichait :
- `API connectée` (car `/api/jobs` répondait).
- `Mode Démo : ON`.
- `Backend assistant indisponible`.

De plus, l'appel direct à `GET /api/assistant/health` sur l'instance `uvicorn` en cours montrait `search_candidates: "unavailable"` et `analyze_cv: "unavailable"`.

---

## 2. Causes exactes identifiées

1. **Affichage prématuré de `Backend assistant indisponible` dans `Assistant.jsx`** : l'état initial `health = null` tombait directement dans la branche `else` affichant `Backend assistant indisponible`, sans état de chargement `checking` ni bouton de rafraîchissement si le backend démarrait après l'ouverture de l'onglet.
2. **`Mode Démo : ON` par défaut dans `DemoModeContext.jsx`** : le contexte global initialise `demoMode` à `true` dans `localStorage` pour les pages non encore livrées (Reda C4). `Assistant.jsx` ne synchronisait pas ce contexte lorsque `GET /api/assistant/health` retournait `status: "ready"`.
3. **`TALENTFLOW_INTERNAL_API_URL` absente de `.env`** : le serveur FastAPI `uvicorn` créait son `AdapterRegistry` par défaut sans l'URL interne locale, laissant les adaptateurs HTTP Bilal et Yassir en `unavailable`.
4. **Timeout du proxy Vite (`frontend/vite.config.js`)** : aucune limite explicite `timeout` / `proxyTimeout` n'était définie pour les inférences CPU Llama 3.1 8B (~70–150 s), exposant le frontend à un risque de coupure proxy sur les requêtes longues.

---

## 3. Fichiers modifiés

| Fichier | Nature | Détail |
| --- | --- | --- |
| [frontend/src/pages/Assistant.jsx](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/pages/Assistant.jsx) | Modifié | Ajout de l'état `checking`, bouton `Actualiser`, désactivation automatique du `Mode Démo` uniquement lorsque `health.status === "ready"`, affichage du nombre d'outils connectés (`4/8 outils`), ajout de la suggestion S4. |
| [frontend/vite.config.js](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/vite.config.js) | Modifié | Ajout de `timeout: 240000`, `proxyTimeout: 240000` sur `/api` et proxy `/health -> http://127.0.0.1:8001`. |
| `.env` (local, hors Git) | Modifié | Ajout de la variable locale `TALENTFLOW_INTERNAL_API_URL` pointant vers `http://127.0.0.1:8001` (aucun secret modifié ni exposé). |
| [tests/c5/test_adapters_and_guardrails.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_adapters_and_guardrails.py) | Modifié | Isolation explicite (`internal_api_url=""`) dans `test_default_registry_marks_undelivered_modules_unavailable` pour rester indépendant d'un serveur local actif. |
| [scripts/c5_phase3_frontend_api_e2e.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/scripts/c5_phase3_frontend_api_e2e.py) | Créé | Script E2E testant `/health`, `/api/assistant/health` et les 4 prompts réels à travers le proxy Vite (`http://localhost:5173`). |

*(Note : aucun fichier Python applicatif de `backend/` ou `src/assistant/` n'a nécessité de modification — les endpoints `POST /api/assistant/chat`, `GET /api/assistant/health`, le chaînage S4 et `response_formatter.py` étaient déjà pleinement compatibles).*

---

## 4. Architecture corrigée

```mermaid
flowchart LR
    UI["React 19 /assistant\n(localhost:5173)"] -->|Proxy Vite 240s| API["FastAPI backend/main.py\n(127.0.0.1:8001)"]
    API --> H["GET /api/assistant/health\nstatus: ready, 4/8 outils"]
    API --> C["POST /api/assistant/chat"]
    C --> MEM["PostgreSQL assistant_sessions"]
    C --> LG["Agent LangGraph (S4 + response_formatter)"]
    LG --> LLM["Ollama llama3.1:8b (11434)"]
    LG --> PG["PostgreSQL get_job / list_jobs (5433)"]
    LG --> BILAL["POST /api/search (Bilal E5 + FAISS)"]
    LG --> YASSIR["GET /api/candidates/{id}/analysis (Yassir ESCO)"]
```

---

## 5. Contrats API vérifiés

- **`GET /health`** -> `200 OK` : `{"status": "healthy", "database": "connected"}`
- **`GET /api/assistant/health`** -> `200 OK` :
  ```json
  {
    "status": "ready",
    "ollama_available": true,
    "postgres_available": true,
    "model": "llama3.1:8b",
    "model_installed": true,
    "mlflow_available": false,
    "adapters": {
      "search_candidates": "connected",
      "analyze_cv": "connected",
      "match_candidate": "unavailable",
      "recommend_candidates": "unavailable",
      "generate_interview": "unavailable",
      "get_job": "connected",
      "list_jobs": "connected",
      "get_recruitment_status": "unavailable"
    }
  }
  ```
- **`POST /api/assistant/chat`** :
  - Requête : `{"message": "...", "history": [{"role": "user|assistant", "content": "..."}], "session_id": "sess_..."}`
  - Réponse : `{"reply": "...", "sources": [...], "session_id": "sess_...", "status": "completed", "tool_calls_used": [...], "latency_seconds": 8.345, "model": "llama3.1:8b"}`

---

## 6. Résultats des tests automatisés

- **Build Frontend Vite** (`cd frontend && npm run build`) : **réussi en `1,69 s`** (`vite v8.4.6`, 0 erreur).
- **Tests unitaires C5** (`pytest tests/c5/ -q`) : **`173 passed, 0 failed`** (dont l'audit de confidentialité `test_privacy_audit_detects_leaks_and_confirms_reports_clean`).

---

## 7. Résultats des 4 tests fonctionnels réels (via proxy Vite `http://localhost:5173`)

Artefact JSON complet : [c5_frontend_backend_e2e.json](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/reports/c5/benchmarks/runs/c5_frontend_backend_e2e.json)

| Test | Prompt réel | HTTP | Statut | Outils exécutés | Sources | Latence |
| --- | --- | --- | --- | --- | --- | --- |
| **Test 1** | « Bonjour, présente-moi tes fonctionnalités. » | `200` | `completed` | `[]` | `0` | `88,187 s` |
| **Test 2** | « Donne-moi les offres d'emploi disponibles. » | `200` | `completed` | `["list_jobs"]` | `10` (`job_00001`..`00010`) | **`8,345 s`** |
| **Test 3** | « Donne-moi les détails de job_00001. » | `200` | `completed` | `["get_job"]` | `1` (`job_00001`) | `76,272 s` |
| **Test 4 (S4)** | « Trouve trois développeurs Python, puis analyse le CV du premier candidat. » | `200` | `completed` | `["search_candidates", "analyze_cv"]` | `3` (`cand_02590`, `cand_02489`, `cand_02394`) | **`85,486 s`** |

Sur **Test 4 (S4)**, la réponse retournée au frontend contient bien les 3 candidats exacts de Bilal (`cand_02590` `0.8065`, `cand_02489` `0.7973`, `cand_02394` `0.7494`), l'analyse ESCO/PostgreSQL exacte de `cand_02590` uniquement, et le rappel de décision par le recruteur humain.

---

## 8. Validation visuelle dans le navigateur (`http://localhost:5173/assistant`)

Vérifiée directement dans le navigateur en conditions réelles :
- **En-tête** : `API connectée` (vert) et **`Mode Démo : OFF`** (désactivé automatiquement dès que le backend assistant répond `ready`).
- **Badge santé Assistant** : **`llama3.1:8b · PostgreSQL OK · 4/8 outils`** (vert/sage).
- **Interaction réelle** : clic sur « Donne-moi les offres d’emploi disponibles. » -> indicateur de chargement affiché puis remplacé en **`4,05 s`** par la vraie liste des 10 offres sur 849, badge outil `list_jobs`, 10 badges sources `job: job_00001..job_00010`, `Session : sess_8df270af48404d38`, **0 bannière d'erreur**.
- **Capture de preuve** : [final_step_14.png](file:///C:/Users/DELL/.gemini/antigravity/brain/fd4376a8-4098-4ae3-8657-c7ee68de7860/browser_evidence/f2add966-fdf5-42b4-9d80-b1301d4f0115/final_step_14.png).

---

## 9. Problèmes encore présents

1. **MLflow arrêté** : `mlflow_available: false` dans `/api/assistant/health` car le serveur MLflow local n'était pas relancé après le redémarrage système (sans impact bloquant sur l'assistant grâce au fallback résilient).
2. **Modules Reda (C4)** : 4/8 outils (`match_candidate`, `recommend_candidates`, `generate_interview`, `get_recruitment_status`) restent `unavailable` tant que `origin/reda` n'est pas livrée.
3. **Latence CPU sur requêtes sans fast-path** : `76–88 s` sur Intel i5 sans GPU pour les réponses nécessitant une inférence complète de Llama 3.1 8B (le proxy Vite est désormais configuré à `240 s` pour éviter toute coupure).

---

## 10. Prochaines étapes

1. Relancer MLflow local (`mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db`) si tu souhaites suivre les métriques en direct pendant la démo.
2. Après ta validation, commiter proprement les améliorations sur la branche de travail et préparer la Pull Request vers `main` avec l'équipe.
