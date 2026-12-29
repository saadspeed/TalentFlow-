# TalentFlow AI — Architecture C5 (Modules 7 & 9)

## 1. Perimetre et responsabilites C5

Le composant C5 couvre :
- **Module 7 — Assistant IA centralise** (`src/assistant/`) : orchestration LLM locale/distante, validation stricte des appels d'outils, adaptateurs vers les modules metier, memoire conversationnelle (Phase 6), API FastAPI (Phase 7), extensions audio/image (Phases 10–11).
- **Module 9 — MLOps** (`mlops/`, `reports/c5/`) : suivi d'experiences MLflow *privacy-by-design*, benchmark reproductible de tool-calling, evaluation comparative multi-LLM, gouvernance des datasets (SHA-256, separation `development` / `test`).

**Regle metier non negociable** : l'assistant est un outil d'aide a la decision. Il ne prononce jamais de decision d'embauche ou de rejet ; la decision finale appartient toujours au recruteur humain.

## 2. Diagramme d'architecture modulaire

```mermaid
flowchart LR
    UI["Frontend React\nAssistant.jsx"] --> API["Backend FastAPI\nPOST /api/assistant/chat\n(Phase 7)"]
    API --> AGENT["Orchestrateur LangGraph\nsrc/assistant/agent.py\n(Phase 4)"]
    AGENT --> MEM["Memoire conversationnelle\n(Phase 6)"]
    AGENT --> LLM["Fournisseur LLM\nsrc/assistant/llm.py\n(LLMManager)"]
    AGENT --> VAL["Contrats & Validation\nsrc/assistant/tool_contracts.py"]
    VAL --> ADP["Adaptateurs metier\nsrc/assistant/adapters/\n(Phase 5)"]

    LLM --> OLLAMA["Ollama\n(OLLAMA_BASE_URL)"]
    ADP --> DB["PostgreSQL 16\n(DATABASE_URL)"]
    ADP --> MODS["Modules C2-C4 & M6/M8\n(Search, CV, Matching, Reco, Interview, Tracking)"]

    BENCH["Benchmark C5\nmlops/benchmarks/runner.py"] --> LLM
    BENCH --> VAL
    BENCH --> EVAL["Evaluateur\nmlops/benchmarks/evaluator.py"]
    BENCH --> TRACK["Tracking MLOps\nmlops/tracking.py"]
    TRACK --> MLFLOW["MLflow Server\n(MLFLOW_TRACKING_URI)"]
    BENCH --> REP["Rapports assainis\nreports/c5/benchmarks/"]
```

## 3. Separation des responsabilites

| Couche | Fichiers | Responsabilite |
|---|---|---|
| **Configuration** | `src/assistant/config.py`, `mlops/config.py` | Lecture portable par variables d'environnement (Windows & Linux/Docker), validation stricte, aucun chemin absolu Windows ni secret en dur. |
| **Fournisseur LLM** | `src/assistant/llm.py` | Communication Ollama via `ChatOllama` + `httpx`, support multi-modeles (`model_name`, `base_url`), `health_check()`, collecte metriques (`latency`, `tokens`, `tok/s`) et metadonnees modele (`digest`, `quantization`). |
| **Contrats & Validation** | `src/assistant/tool_contracts.py`, `src/assistant/tool_validation.py`, `mlops/benchmarks/tool_schemas.py` | **Source de verite unique** : modeles Pydantic v2 stricts (`extra="forbid"`, `strict=True`), normalisation sure (`str -> int`), enveloppe `ToolResult`, generation des schemas JSON Ollama. |
| **Adaptateurs metier** | `src/assistant/adapters/` *(Phase 5)* | Traduction entre les arguments canoniques C5 et les endpoints/services des camarades (C1–C4) ou PostgreSQL. Gestion uniforme des services indisponibles (`status="unavailable"`). |
| **Orchestration LangGraph** | `src/assistant/agent.py` *(Phase 4)* | Graphe d'etats, routage LLM <-> outils, garde-fous `max_tool_calls`, gestion d'erreurs et cadrage securite. |
| **API FastAPI** | `backend/routers/assistant.py` *(Phase 7)* | Exposition de `POST /api/assistant/chat` et `GET /api/assistant/health` compatibles avec `frontend/src/pages/Assistant.jsx`. |
| **Benchmark** | `mlops/benchmarks/` | Runner multi-modeles, echantillonnage stratifie, sauvegarde progressive/reprise, evaluateur detaille, scripts de comparaison et graphiques. |
| **MLOps** | `mlops/tracking.py` | Enregistrement MLflow strictement sans PII/prompts/reponses, liste blanche de metriques, tracabilite Git + SHA-256 dataset. |
| **Tests** | `tests/c5/` | Tests unitaires 100 % mockes (executables sans Ollama ni MLflow) + marqueurs d'integration separes. |

## 4. Dependances avec les autres membres

- **C1 / Base de donnees & Offres (Module 1)** : tables `candidates` et `job_offers` deja operationnelles ; `GET /api/jobs/{job_id}`, `POST/PUT /api/jobs` a finaliser.
- **C2 — Recherche intelligente (Module 2)** : `src/search/` actuellement vide ; contrat `POST /api/search` a valider.
- **C3 — Analyse CV (Module 3)** : `src/cv_analysis/` actuellement vide ; contrat `GET /api/candidates/{id}/analysis`.
- **C4 — Matching & Recommandation (Modules 4 & 5)** : `src/matching/` et `src/recommendation/` actuellement vides.
- **Modules 6 & 8 (Entretiens & Suivi)** : `src/interview/` et tables/routes `/api/tracking` actuellement absents.

Grace a la couche `adapters/` et aux contrats centralises, C5 peut developper et tester les Phases 3 et 4 de facon entierement decouplee sans redoubler le travail des camarades.
