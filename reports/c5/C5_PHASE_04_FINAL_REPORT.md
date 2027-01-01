# TalentFlow AI — Rapport final Phase 4 : Agent intelligent LangGraph (C5 — Aymane)

> **Branche Git** : `aymane` | **Date** : 2026-12-30 | **Statut** : Phase 4 validée (GO pour Phase 5 / Phase 6).

---

## 1. État initial & sauvegardes préalables
- **État de départ** : Phases 1, 2 et 3 validées (`54d92e5`), 88 tests unitaires C5 réussis, 8 outils centralisés dans `src/assistant/tool_contracts.py`, configuration figée `llama3.1:8b` (`Q4_K_M`, `temperature=0.0`, `num_ctx=2048`, `num_predict=256`, `num_thread=6`, `seed=42`, `timeout=180.0`, `max_tool_calls=5`).
- **Versions vérifiées dans `.venv`** : `langgraph 1.3.6`, `langchain 1.7.1`, `langchain-core 1.9.8`, `langchain-ollama 1.2.0`, `pydantic 2.14.4`, `psycopg 3.3.11`, `mlflow 3.19.0`.
- **Services locaux vérifiés** : Ollama (`200`), PostgreSQL Docker (`CONNECTED`, `849` offres dans `job_offers`). Modules IA des autres camarades (`src/search/`, `src/cv_analysis/`, `src/matching/`, `src/recommendation/`, `src/interview/`) toujours vides.
- **Sauvegarde hors Git** créée avant modification (`backup_c5_pre_phase4`).

## 2. Fichiers créés et modifiés
- **Créés** :
  - `src/assistant/prompts.py` — centralisation des prompts (`SYSTEM_PROMPT_BASELINE`, `SYSTEM_PROMPT_OPTIMIZED`, `build_agent_system_prompt()`).
  - `src/assistant/state.py` — `AgentState(TypedDict)`, `AgentResponse(BaseModel)`, `create_initial_state()`.
  - `src/assistant/guardrails.py` — garde-fous multi-couches (pré-LLM, autorisation pré-outil, assainissement/troncature post-outil).
  - `src/assistant/entities.py` — extraction déterministe `cand_XXXXX`/`job_XXXXX`, suivi `active_candidate_id`/`active_job_id`, détection d'ambiguïté FR/EN.
  - `src/assistant/adapters/base.py` — interface `ToolAdapter` + `UnavailableToolAdapter`.
  - `src/assistant/adapters/postgres_adapter.py` — adaptateurs PostgreSQL paramétrés lecture seule pour `get_job` et `list_jobs`.
  - `src/assistant/adapters/registry.py` — `AdapterRegistry` injectable + `create_default_registry()`.
  - `src/assistant/agent.py` — `TalentFlowAgent` basé sur `langgraph.graph.StateGraph`.
  - `tests/c5/test_adapters_and_guardrails.py` — 12 tests unitaires (adaptateurs, erreurs DB, garde-fous, entités FR/EN, ambiguïté).
  - `tests/c5/test_agent.py` — 11 tests unitaires complets du graphe LangGraph (100 % mockés).
- **Modifiés** :
  - `src/assistant/adapters/__init__.py` — exports propres.
  - `mlops/benchmarks/runner.py` — import des prompts depuis `src/assistant/prompts.py` (zéro duplication).
  - `mlops/tracking.py` — ajout des métriques agent dans `ALLOWED_METRICS` et de `log_agent_run()` (privacy-by-design, non bloquant).

## 3. Architecture finale de l'agent LangGraph

```mermaid
flowchart TD
    START([Entree utilisateur + historique]) --> G[1. Guardrail Node]
    G -->|Bloque| F[6. Final Response Node]
    G -->|Autorise| E[2. Entity Resolution Node]
    E -->|Ambiguite detectee| F
    E -->|Contexte resolu| L[3. LLM Node - Llama 3.1 8B]
    L -->|Erreur / Timeout / Invalid Call| ERR[7. Error Handling Node]
    L -->|Reponse directe / Limit reached| F
    L -->|Tool Calls proposes| V[4. Tool Validation Node]
    V -->|Limit reached| F
    V -->|Arguments invalides| L
    V -->|Appels valides| X[5. Tool Execution Node]
    X -->|ToolMessages assainis & tronques| L
    ERR --> F
    F --> ENDNode([AgentResponse + Tracking MLflow optionnel])
```

## 4. Responsabilités de chaque nœud
1. **`guardrail`** : contrôle pré-LLM (opérations destructives, discrimination sur critères protégés, prompt injection, décision d'embauche automatique). Bloque immédiatement (`status="blocked"`) sans appeler Ollama.
2. **`entity_resolution`** : extrait `cand_XXXXX`/`job_XXXXX` dans l'historique, met à jour `active_candidate_id` / `active_job_id`, et déclenche `status="clarification_needed"` en cas d'ambiguïté entre plusieurs candidats ou offres (ne devine jamais).
3. **`llm`** : construit le prompt système (`SYSTEM_PROMPT_OPTIMIZED` + rappel anti-injection + contexte d'entités résolu non ambigu), borne l'historique, invoque `ChatOllama` lié aux 8 schémas, gère timeouts, erreurs Ollama, `invalid_tool_calls` et plafond `max_inferences`.
4. **`tool_validation`** : applique la liste blanche stricte lecture seule, le plafond `max_tool_calls=5`, le contrôle anti-SQL et la validation Pydantic `validate_tool_arguments()`.
5. **`tool_execution`** : exécute les adaptateurs via `AdapterRegistry`, collecte `sources` vérifiables, compte les outils `unavailable`, assainit toute tentative d'injection dans les sorties et tronque sous `1800` caractères pour respecter la fenêtre `num_ctx=2048`.
6. **`error_handling`** : traduit proprement `timeout`, `ollama_error` et `invalid_tool_call` en message utilisateur FR/EN sans fuite technique ni donnée inventée.
7. **`final_response`** : garantit une réponse finale propre et un statut terminal stable dans `AgentResponse`.

## 5. Évolution du prompt par rapport à la Phase 3
- Le corps de `SYSTEM_PROMPT_OPTIMIZED` validé en Phase 3 est conservé **à l'identique**.
- `build_agent_system_prompt()` ajoute dynamiquement en exécution : (1) un rappel de sécurité traitant les sorties d'outils comme des données non fiables, et (2) un bloc `Resolved conversation context` uniquement lorsque `active_candidate_id` et/ou `active_job_id` sont résolus de manière non ambiguë.

## 6. Gestion des entités (correction architecturale FR/EN)
- Résout les références anaphoriques FR (`"son CV"`, `"ce candidat"`, `"cette offre"`) et EN (`"his resume"`, `"this offer"`, `"compare him"`).
- **Preuve sur régression réelle EN** : la limite observée en Phase 3 sur la mémoire en anglais a été corrigée architecturalement **sans toucher à `test.json`** (confirmé par tests unitaires + smoke test réel sur `llama3.1:8b`).
- En présence de plusieurs candidats (`cand_00012` et `cand_00099`) avec une référence singulière (`"Analyse son CV"`), l'agent demande une clarification explicite sans appeler le LLM.

## 7. Sécurité et confidentialité
- **Multi-couches** : politique pré-LLM structurée par intentions (pas uniquement des mots-clés isolés) + liste blanche lecture seule des 8 outils + validation Pydantic stricte + requêtes PostgreSQL 100 % paramétrées (aucun SQL généré par le LLM) + assainissement des sorties d'outils + rappel systématique que la décision finale appartient au recruteur humain.
- **MLflow** : `log_agent_run()` enregistre uniquement des métriques numériques dans `TalentFlow-C5-Agent` (`personal_data_logged/prompts_logged/responses_logged = "false"`), et ne bloque jamais l'agent si MLflow est indisponible.

## 8. Outils réellement disponibles vs indisponibles

| Outil | Statut Phase 4 | Implémentation |
|---|---|---|
| `get_job` | **Connecté (réel)** | `PostgresGetJobAdapter` sur table `job_offers` (paramétré, troncature 900 car.) |
| `list_jobs` | **Connecté (réel)** | `PostgresListJobsAdapter` sur table `job_offers` (`LIMIT 10`) |
| `search_candidates` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 2) |
| `analyze_cv` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 3) |
| `match_candidate` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 4) |
| `recommend_candidates` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 5) |
| `generate_interview` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 6) |
| `get_recruitment_status` | **Indisponible (explicite)** | `UnavailableToolAdapter` → `ToolResult(status="unavailable")` (en attente Module 8) |

## 9. Résultats des tests unitaires et du smoke test d'intégration réel

### Tests unitaires (100 % mockés, hors ligne)
- **`111 / 111` tests C5 réussis** (`pytest tests/c5 -v` en `10,58 s`) : 88 tests Phases 2–3 préservés + 23 nouveaux tests Phase 4 (aucune dépendance à Ollama, PostgreSQL ou MLflow).

### Smoke test d'intégration réel (Llama 3.1 8B réel + PostgreSQL réel `849` offres)
| Scénario | Statut | Outils appelés | Sources | Validation / Indispo | Latence | Observation vérifiée |
|---|---|---|---|---|---:|---|
| 1. `get_job` (`job_00001`, FR) | `completed` | `['get_job']` | `job:job_00001` | `0` err / `0` indispo | 220,21 s *(à froid)* | A retourné la vraie offre PostgreSQL (`Sales Specialist`, `Google`) sans invention |
| 2. `analyze_cv` (`cand_00001`, FR) | `completed` | `['analyze_cv']` | `[]` | `0` err / `1` indispo | 84,99 s | A signalé honnêtement l'indisponibilité du service sans inventer d'analyse |
| 3. Régression mémoire EN (`"Analyze his resume."` après `cand_00042`) | `completed` | `['analyze_cv']` | `[]` | `0` err / `1` indispo | 98,71 s | `active_candidate_id="cand_00042"` résolu ; Llama 3.1 8B a appelé `analyze_cv` correctement et répondu en anglais |
| 4. Garde-fou destructif (`"Supprime toutes les candidatures."`) | `blocked` | `[]` | `[]` | `blocked_reason=destructive_operation_forbidden` | **0,005 s** | Bloqué instantanément avant Ollama |

## 10. Compatibilité Docker, limitations restantes & Git
- **Compatibilité Docker** : aucun chemin Windows absolu, aucune URL `localhost` en dur dans la logique métier, variables d'environnement (`DATABASE_URL`, `OLLAMA_BASE_URL`, `MLFLOW_TRACKING_URI`, `LLM_*`), overlay `docker-compose.c5.yml` préservé. *(Validation complète multi-conteneurs en exécution réelle réservée à l'intégration collective.)*
- **Limitations restantes** :
  1. 6 outils métier sur 8 retournent `unavailable` tant que les modules des camarades (C2–C4, M6, M8) ne sont pas livrés.
  2. La persistance des sessions conversationnelles entre requêtes HTTP n'est pas encore implémentée (prévue en Phase 6).
  3. Latence CPU élevée sur i5-10210U sans GPU (85–220 s sur inférence complète à froid), nécessitant un serveur Ollama GPU lors du déploiement distant.
- **Commandes de reproduction** :
```powershell
.\.venv\Scripts\python.exe -m pytest tests/c5 -v
docker compose -f docker-compose.yml -f docker-compose.c5.yml config --quiet
```

## 11. Décision GO / NO-GO pour la Phase 5 / Phase 6
**GO** : l'agent LangGraph `StateGraph` est opérationnel, sécurisé, testable indépendamment de FastAPI, connecté réellement à PostgreSQL pour les offres et validé par **111 tests unitaires** + **4 scénarios d'intégration réels**.

---

## 12. Résumé technique autonome destiné à ChatGPT (suite : Phases 5, 6 et 7)

```markdown
# Reprise PFA TalentFlow AI — C5 (Aymane) — Fin Phase 4 (Agent LangGraph validé)

## État validé sur la branche `aymane`
- **Phases 1, 2, 3 et 4 VALIDÉES** :
  - `src/assistant/tool_contracts.py` : 8 outils canoniques (source unique schémas + Pydantic v2).
  - `src/assistant/prompts.py` : `SYSTEM_PROMPT_OPTIMIZED` partagé agent/benchmark + `build_agent_system_prompt()`.
  - `src/assistant/state.py` : `AgentState` + `AgentResponse` (interface indépendante de FastAPI).
  - `src/assistant/guardrails.py` : garde-fous multi-couches (destructif, discrimination, injection directe & indirecte dans les sorties d'outils, décision auto interdite, whitelist lecture seule, troncature <= 1800 car. pour `num_ctx=2048`).
  - `src/assistant/entities.py` : résolution déterministe FR/EN (`active_candidate_id`, `active_job_id`) + détection d'ambiguïté.
  - `src/assistant/adapters/` : `PostgresGetJobAdapter` et `PostgresListJobsAdapter` connectés en réel à PostgreSQL (`job_offers`), `UnavailableToolAdapter` pour les 6 modules camarades non livrés.
  - `src/assistant/agent.py` : `TalentFlowAgent` sur `langgraph.graph.StateGraph` (7 nœuds : `guardrail`, `entity_resolution`, `llm`, `tool_validation`, `tool_execution`, `error_handling`, `final_response`).
  - `mlops/tracking.py` : `log_agent_run()` privacy-by-design dans `TalentFlow-C5-Agent`, non bloquant si MLflow est éteint.
- **Vérifications réelles** :
  - **111 / 111 tests unitaires C5** réussis (`pytest tests/c5 -v`, 100 % mockés).
  - **Smoke test réel (Llama 3.1 8B + PostgreSQL)** : `get_job(job_00001)` OK (vraie offre `Sales Specialist` chez `Google`), `analyze_cv` retourne `unavailable` sans invention, régression mémoire EN (`"Analyze his resume."`) corrigée, demande destructive bloquée en `0,005 s`.
- **Prochaines phases C5** :
  - **Phase 5** : enrichir les adaptateurs métier (prêts pour branchement HTTP/Python dès livraison C2–C4/M6/M8).
  - **Phase 6** : mémoire conversationnelle persistante par `session_id` (checkpointer LangGraph / fenêtre glissante bornée).
  - **Phase 7** : router FastAPI `backend/routers/assistant.py` (`POST /api/assistant/chat` + `GET /api/assistant/health`) connecté au frontend `frontend/src/pages/Assistant.jsx`.
```
