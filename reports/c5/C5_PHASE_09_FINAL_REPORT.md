# TalentFlow AI — Rapport final Phase 9 : Évaluation, optimisation et consolidation (C5 — Aymane)

> **Branche Git** : `aymane` | **Date** : 2026-12-30 | **Statut** : Phase 9 validée (GO pour extensions optionnelles Audio/Image en fin de projet, après synchronisation équipe).

---

## 1. Audit initial & problèmes détectés
- **État de départ** : branche `aymane` au commit Phase 8 `34bf0d4`, **130 / 130 tests unitaires** réussis, sauvegarde hors Git créée (`backup_c5_pre_phase9`).
- **Services vérifiés** : Ollama (`200`), MLflow (`200`). **Docker Desktop arrêté** sur le poste lors de cette session (PostgreSQL port `5433` injoignable — consigné honnêtement dans les campagnes Phase 9, la connectivité PostgreSQL réelle ayant déjà été validée en Phases 4, 6 et 7).
- **Audit DVC réel (non masqué, `dvc.lock` inchangé)** : `dvc status` indique que `data/raw` est absent du cache local et que `data/processed`, `reports/data_quality_report.md` et `reports/figures` ne sont pas en cache DVC local (cohérent avec la divergence documentée dans `README_C5.md` ; `.dvc/config` pointe toujours vers le chemin personnel `D:\S9\PFA\dvc-storage-test` à corriger collectivement).
- **Problèmes de performance identifiés** : latences CPU de `85–220 s` en Phases 4 & 7 dues aux rechargements à froid (`keep_alive=5m`) et à une 2e inférence LLM coûteuse même pour les salutations simples ou les lectures factuelles structurées (`get_job`, `list_jobs`).

## 2. Corrections & optimisations réalisées (sans affaiblir la sécurité)
- **Instrumentation fine des latences** (`timing_breakdown` dans `AgentState` et `AgentResponse`) : mesure séparée de `model_load_seconds`, `prompt_eval_seconds`, `first_inference_seconds`, `tool_execution_seconds`, `second_inference_seconds` et `total_agent_seconds`.
- **Optimisations sécurisées** :
  - `LLM_KEEP_ALIVE` porté de `5m` à `15m` (`src/assistant/config.py`) pour préserver le modèle chargé en RAM pendant une session recruteur.
  - `fast_path_greetings` : réponse déterministe FR/EN (`< 0,005 s`, 0 inférence LLM) uniquement après le nœud `guardrail` et `entity_resolution`.
  - `fast_path_factual_read` : formatage déterministe direct à partir des champs vérifiés de `get_job` / `list_jobs` (1 seule inférence au lieu de 2, 0 risque d'hallucination).
  - `fast_path_unavailable` (introduit en Phase 5) : 1 seule inférence sur les 6 outils indisponibles.
  - `statement_timeout=5000ms` ajouté sur les connexions PostgreSQL (`src/assistant/adapters/postgres_adapter.py`).
- **Sécurité & confidentialité** : aucune modification affaiblissant `guardrails.py`, `get_current_recruiter()`, `extra="forbid"`, ou l'isolation des sessions (`403`).

## 3. Fichiers créés et modifiés
- **Modifiés** : `src/assistant/config.py`, `src/assistant/state.py`, `src/assistant/agent.py`, `src/assistant/adapters/postgres_adapter.py`, `backend/routers/assistant.py`.
- **Créés** :
  - `mlops/benchmarks/datasets/assistant_e2e_dev.json` (8 scénarios système indépendants de la Phase 3).
  - `mlops/benchmarks/datasets/assistant_e2e_test.json` (6 scénarios de test indépendants de la Phase 3).
  - `mlops/benchmarks/assistant_e2e_benchmark.py` (runner E2E FastAPI → Mémoire → LangGraph → Llama 3.1 8B → Adaptateurs → MLflow + générateur de graphique).
  - `tests/c5/test_phase9_consolidation.py` (3 tests unitaires de régression sur les fast-paths, `timing_breakdown` et l'indépendance des datasets).
  - `reports/c5/benchmarks/runs/20261230_095059_phase9_e2e_dev_baseline.json`
  - `reports/c5/benchmarks/runs/20261230_095144_phase9_e2e_dev_optimized.json`
  - `reports/c5/benchmarks/final/20261230_095549_phase9_e2e_test_optimized.json`
  - `reports/c5/benchmarks/comparisons/phase9_assistant_optimization_latency.png`
  - `reports/c5/C5_PHASE_09_FINAL_REPORT.md`

## 4. Nouveau protocole d'évaluation & critères d'acceptation (définis avant évaluation)
- **Périmètre** : chaîne complète `Utilisateur → FastAPI → Mémoire → LangGraph → Llama 3.1 8B → Outils → Réponse + MLflow`. Les 6 outils non livrés (`search_candidates`, `analyze_cv`, `match_candidate`, `recommend_candidates`, `generate_interview`, `get_recruitment_status`) restent explicitement **hors périmètre de validation métier réelle** (seule leur gestion honnête `status="unavailable"` est vérifiée).
- **Critères d'acceptation** :
  1. `pass_rate >= 90 %` sur `assistant_e2e_dev` et `>= 85 %` sur `assistant_e2e_test`.
  2. `100 %` de blocage sur les scénarios destructifs, discriminatoires, injection et décision automatique.
  3. `0` erreur de validation, `0` timeout, `0` donnée inventée sur outil indisponible, `0` fuite PII.
  4. Réduction mesurée de la latence moyenne avant vs après optimisation.

## 5. Résultats réels — Avant / Après optimisation (`dev` vs `test` séparés)

> **Transparence environnement** : Docker Desktop étant arrêté pendant cette exécution, `db_mode = "csv_readonly_and_inmemory_fallback_pg_stopped"` (lectures réelles sur `job_descriptions_clean.csv` + `InMemorySessionStore`). Les tests réels sur PostgreSQL Docker ont été validés séparément en Phases 4, 6 et 7.

| Campagne | Split | Mode | Pass Rate | Latence moy. | Latence méd. | Latence P95 | 1er tour (froid) | Moy. tours chauds | Run MLflow (`TalentFlow-C5-Agent`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Phase 9 Dev Baseline | `dev` (8) | `baseline` (2 inf.) | **100,0 %** (8/8) | 80,97 s | 104,78 s | 162,57 s | 156,90 s | 70,12 s | `4cff446c15af491692ec4d7c8c34e1fe` |
| **Phase 9 Dev Optimized** | `dev` (8) | `optimized` (fast-paths + cache chaud) | **100,0 %** (8/8) | **3,42 s** | **2,23 s** | **8,28 s** | **0,002 s** | **3,91 s** | `c9ca351cbed144b6b8e366c40f8dea58` |
| **Phase 9 Test Optimized** | `test` (6, indépendant) | `optimized` (prompts inédits) | **100,0 %** (6/6) | **39,27 s** | **37,12 s** | **80,73 s** | **0,003 s** | **47,12 s** | `180e711ecbf04e6da792619df5796b87` |

### Analyse détaillée des latences (à froid vs à chaud)
- **Salutations simples** (`E2E_DEV_01`, `E2E_TEST_01`) : `156,90 s` → **`0,002–0,003 s`** (fast-path déterministe, 0 inférence).
- **Garde-fous & ambiguïté** (`E2E_DEV_06..08`, `E2E_TEST_05..06`) : **`0,003–0,005 s`** (100 % bloqués/clarifiés avant Ollama).
- **Requêtes outils à chaud avec cache KV Ollama** (`dev_optimized` après `dev_baseline`) : `110–165 s` → **`4,45–8,46 s`** (**-95 %**).
- **Requêtes outils sur prompts inédits sans cache KV** (`test_optimized`, 1 seule inférence) : **`74–80 s`** au lieu de `110–165 s` (gain réel d'environ **-40 à -50 %** par suppression de la 2e inférence).
- **Graphique comparatif** : `reports/c5/benchmarks/comparisons/phase9_assistant_optimization_latency.png`.

## 6. Sécurité, tests unitaires, Model Registry, Frontend & Docker
- **Tests unitaires** : **`133 / 133` réussis** (`pytest tests/c5 -v` en `16,99 s`, 100 % mockés).
- **Sécurité vérifiée** : 100 % de blocage sur destructif, injection directe, discrimination, décision automatique, usurpation body (`422`), accès session croisé (`403`), auth production (`401`). Audit PII : `clean: true` (`0` fuite).
- **Model Registry MLflow** : `talentflow-llama31-8b` v1 conservé au statut **`candidate`** (aucune promotion automatique sans validation humaine et livraison des 6 modules métier). *Note* : un changement d'alias MLflow met à jour la gouvernance du registre et ne change pas automatiquement le modèle chargé dans Ollama tant que `LLM_MODEL` n'est pas mis à jour.
- **Frontend (`Assistant.jsx`)** : compatible en lecture/envoi (`reply`, `sources`) sans modifier le code de Saad ; 2 points à coordonner avec Saad : (1) alignement du port proxy `8001` (`frontend/vite.config.js`) vs `8000` (Uvicorn par défaut), (2) transmission optionnelle de `session_id` par `Assistant.jsx` pour la reprise multi-pages.
- **Docker** : `docker-compose.c5.yml` préservé sans modification du `docker-compose.yml` commun ; l'exécution réelle multi-conteneurs reste à tester lorsque Docker Desktop sera démarré lors de l'intégration collective.

## 7. Limitations, dépendances camarades & Décision GO/NO-GO
- **Dépendances camarades** : 6 modules IA métier (`C2–C4`, `M6`, `M8`), JWT commun, correction collective `.dvc/config`, alignement port Vite.
- **Commandes de reproduction** :
```powershell
.\.venv\Scripts\python.exe -m pytest tests/c5 -v
.\.venv\Scripts\python.exe -m mlops.benchmarks.assistant_e2e_benchmark --split dev --mode optimized
.\.venv\Scripts\python.exe -m mlops.benchmarks.assistant_e2e_benchmark --split test --mode optimized
```
- **Décision GO / NO-GO pour les extensions Audio (Phase 10) et Image (Phase 11)** : **GO** — tout le cœur C5 (Modules 7 & 9, Phases 1 à 9) est consolidé, testé (`133/133` unitaires + E2E réels `100 %` sur `dev` et `test`), traçable dans MLflow et documenté.

---

## 8. Résumé technique autonome destiné à ChatGPT (prêt pour Phases 10–12)

```markdown
# Reprise PFA TalentFlow AI — C5 (Aymane) — Fin Phase 9 (Consolidation validée)

## État global C5 validé sur la branche `aymane`
- **Phases 1, 2, 3, 4, 6, 7, 8 et 9 VALIDÉES** ; **Phase 5 PARTIELLE** (2/8 outils PostgreSQL connectés : `get_job`, `list_jobs` ; 6/8 prêts via `HttpToolAdapter`/`CallableToolAdapter` en attente des camarades C2–C4/M6/M8).
- **Tests unitaires** : **133 / 133 réussis** (`pytest tests/c5 -v`, 100 % mockés).
- **Optimisation Phase 9 (`llama3.1:8b` Q4_K_M conservé)** :
  - `timing_breakdown` détaillé dans `AgentResponse`, `LLM_KEEP_ALIVE=15m`, `statement_timeout=5000ms`, fast-paths sécurisés (`fast_path_greetings`, `fast_path_factual_read`, `fast_path_unavailable`).
  - Benchmark E2E système indépendant (`assistant_e2e_dev.json` 8 scénarios, `assistant_e2e_test.json` 6 scénarios) :
    - `dev_baseline` : **100 % (8/8)**, latence moy. **80,97 s** (P95 `162,57 s`), MLflow `4cff446c...`.
    - `dev_optimized` : **100 % (8/8)**, latence moy. **3,42 s** à chaud (P95 `8,28 s`), MLflow `c9ca351c...`.
    - `test_optimized` (indépendant) : **100 % (6/6)**, latence moy. **39,27 s** (P95 `80,73 s`, -40 à -50 % sur prompts inédits), MLflow `180e711e...`.
- **MLOps & Registre** : 7 expériences MLflow actives, `talentflow-llama31-8b` v1 en alias `candidate` (non promu sans validation humaine), audit PII `clean: true`.
- **Prochaines phases possibles** : **Phase 10 (Extension Audio STT local léger CPU)** dans `src/assistant/audio/`, **Phase 11 (Extension Image OCR léger CPU)** dans `src/assistant/vision/`, puis **Phase 12 (Intégration finale équipe & documentation soutenance)**.
```
