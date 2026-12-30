# TalentFlow AI — Rapport final Phase 8 : MLOps global (C5 — Aymane)

> **Branche Git** : `aymane` | **Date** : 2026-12-30 | **Module** : Module 9 — MLOps global | **Statut** : Phase 8 validée (GO pour Phase 9 / intégration finale).

---

## 1. Audit initial & sauvegardes
- **Point de départ vérifié** : branche `aymane` au commit Phase 7 `ed19d56`, **123 / 123 tests unitaires** réussis, MLflow `3.19.0` (support natif des alias Model Registry), 2 expériences existantes (`TalentFlow-C5-LLM` id=1, `TalentFlow-C5-Agent` id=2) et 8 runs préservés.
- **Sauvegarde hors Git** créée avant toute modification (`backup_c5_pre_phase8` : `mlops/`, `tests/c5/`).
- **Manques MLOps identifiés avant Phase 8** : expériences MLflow des modules camarades absentes, pas d'interface commune multi-modules, pas de capture automatique des hashes DVC / versions de dépendances, pas de Model Registry avec alias & rollback, pas de monitoring structuré en 3 couches ni de porte de gouvernance / audit PII automatisé.

## 2. Fonctionnalités MLOps existantes réutilisées (sans duplication)
- `mlops/config.py` et `mlops/tracking.py` (`TrackingManager`, liste blanche `ALLOWED_METRICS`, privacy-by-design, SHA-256 des datasets, Git commit/dirty).
- `dvc.yaml`, `dvc.lock`, `data/raw.dvc` (DVC local uniquement — aucun stockage distant configuré).
- `mlops/benchmarks/` (runner, evaluator, compare_models, validate_dataset).

## 3. Nouveaux composants & fichiers créés / modifiés
- **Modifiés** :
  - `mlops/config.py` — ajout des 7 expériences MLflow canoniques + `get_experiment_name()` + `manifests_dir` + chemins DVC locaux.
  - `mlops/tracking.py` — extension de `TrackingManager` : `PROPOSED_MODULE_METRICS` (distinguant clairement métriques proposées C2–C4 vs métriques réelles C5), `get_dvc_versions()`, `get_dependency_versions()`, `sanitize_hyperparameters()`, `ensure_all_experiments()`, `log_module_experiment()`.
- **Créés** :
  - `mlops/governance.py` — `GovernanceThresholds`, `GovernanceEvaluation`, `evaluate_governance_gate()` (blocage strict sans validation humaine), `audit_directory_for_pii_and_secrets()`.
  - `mlops/registry.py` — `ModelManifest` (manifeste JSON reproductible sans dupliquer les poids 4,9 Go d'Ollama), `ModelRegistryManager` (alias MLflow 3.x : `candidate`, `validated`, `deployed`, `previous_deployed`, `archived`, + `rollback()`).
  - `mlops/monitoring.py` — `MonitoringThresholds`, `MonitoringReport`, `evaluate_monitoring_snapshot()` séparant **monitoring technique**, **qualité IA** et **évaluation métier / dérive** (`insufficient_data` explicite si volume < seuil).
  - `reports/c5/manifests/talentflow-llama31-8b_v3_threads6.json` — manifeste réel enregistré pour `llama3.1:8b` (`v3_threads6`).
  - `docs/C5_MLOPS_TEAM_GUIDE.md` — guide d'utilisation MLOps pour toute l'équipe (avec exemples explicitement marqués illustratifs).
  - `tests/c5/test_mlops_global.py` — 7 tests unitaires complets (mockés, hors ligne).

## 4. Architecture MLOps globale & Diagramme du cycle de vie des modèles

```mermaid
flowchart LR
    EXP["1. Experimentation\nlog_module_experiment / runner.py"] --> REPRO["2. Reproductibilite\nGit + DVC local + SHA-256 + Deps"]
    REPRO --> EVAL["3. Evaluation\nDev / Test separes"]
    EVAL --> REG_C["4. Model Registry\nAlias: candidate\n(Manifeste JSON sans poids)"]
    REG_C --> GATE["5. Governance Gate\nSeuils + Privacy + Audit PII"]
    GATE -->|Echec| REJ["Rejete / Bloque"]
    GATE -->|OK + Validation Humaine| REG_V["6. Alias: validated"]
    REG_V --> REG_D["7. Alias: deployed\n(precedent -> previous_deployed)"]
    REG_D --> MON["8. Monitoring 3 couches\nTechnique / Qualite IA / Metier"]
    MON -->|Incident / Degradation| RB["Rollback instantane\nprevious_deployed -> deployed\nfaulty -> archived"]
```

## 5. Expériences MLflow & Run IDs réels vérifiés

Toutes les expériences sont créées et actives dans `mlflow.db` (`http://127.0.0.1:5000`), en préservant 100 % des runs précédents :

| ID | Expérience MLflow | Statut | Runs réels enregistrés |
|---:|---|---|---|
| `1` | `TalentFlow-C5-LLM` | Active (C5 réel) | 6 runs (`1b23013e...`, `3de840d8...`, `54a7c330...`, `9517783b...`, `234b6f17...` dev70, `a2f2db9a...` test30) |
| `2` | `TalentFlow-C5-Agent` | Active (C5 réel) | 2 runs E2E (`f27b4078e5844d308d114bf5fd9a5b85`, `e6954a933c57498590d48c584d77d3a1`) |
| `3` | `TalentFlow-Search` | Prête (en attente C2) | 0 (aucun run inventé) |
| `4` | `TalentFlow-CV-Analysis` | Prête (en attente C3) | 0 (aucun run inventé) |
| `5` | `TalentFlow-Matching` | Prête (en attente C4) | 0 (aucun run inventé) |
| `6` | `TalentFlow-Recommendation` | Prête (en attente C4) | 0 (aucun run inventé) |
| `7` | `TalentFlow-Interview` | Prête (en attente M6) | 0 (aucun run inventé) |

## 6. Versioning DVC local & Model Registry
- **DVC local uniquement** (aucun Google Drive ni stockage distant ajouté) : `TrackingManager.get_dvc_versions()` capture automatiquement `dvc_raw_md5 = 320403eaed146aa6a4b87bf2bbf4b209.dir` et `dvc_processed_md5 = bfd154a1b0e9e76e1be2ec6aeef94fe8.dir` depuis `data/raw.dvc` et `dvc.lock`.
- **Model Registry MLflow 3.19.0** :
  - Modèle réel enregistré : **`talentflow-llama31-8b`**, version **`1`**, alias **`candidate`**, lié au run réel `a2f2db9aaff8400c8c6fabedf914b923` et au manifeste `reports/c5/manifests/talentflow-llama31-8b_v3_threads6.json` (`digest: 46e0c10c039e...`, `quantization: Q4_K_M`, `8.0B`).
  - **Conformité gouvernance** : laissé volontairement au statut `candidate` (`evaluate_governance_gate()` passe reproductibilité, seuils et confidentialité, et bloque la promotion tant qu'une validation humaine explicite `human_approved=True` n'est pas signée).
  - **Aucun modèle des camarades** n'a été enregistré artificiellement.

## 7. Monitoring, gouvernance, sécurité & confidentialité
- **Monitoring 3 couches** (`mlops/monitoring.py`) : sépare explicitement le monitoring technique (latence, timeouts, disponibilité Ollama/PostgreSQL/MLflow, état des 8 outils), la qualité IA (tool accuracy, validation errors) et l'évaluation métier (`drift_detection_status = "insufficient_data"` tant que le volume réel < `min_samples_for_drift = 100`).
- **Audit de confidentialité automatisé** (`audit_directory_for_pii_and_secrets(reports/c5)`) : **`13` fichiers scannés, `0` fuite PII / email / secret détectée (`clean: true`)**.
- **Limitation d'authentification provisoire documentée** : en développement local (`MLOPS_ENVIRONMENT=development`), `backend/routers/assistant.py` accepte un en-tête `X-Recruiter-Id` injectable (non cryptographiquement signé) pour la compatibilité locale ; en production (`MLOPS_ENVIRONMENT=production`), `ASSISTANT_API_TOKEN` Bearer est exigé (`401`), et devra être remplacé par le système JWT/OAuth commun de l'équipe afin qu'aucune identité de session ne puisse être usurpée par un simple en-tête client.
- **Compatibilité Frontend (`Assistant.jsx`)** : `POST /api/assistant/chat` est compatible sans modifier le travail de Saad ; pour activer la reprise automatique de `session_id` côté UI et aligner le port proxy Vite (`8001` dans `frontend/vite.config.js` vs `8000` Uvicorn par défaut), une synchronisation courte avec Saad est recommandée.

## 8. Résultats des tests & commandes de reproduction
- **Tests unitaires C5** : **`130 / 130` réussis** (`pytest tests/c5 -v` en `12,51 s`, 100 % mockés sans Ollama ni MLflow : `123` préservés + `7` nouveaux tests Phase 8).
- **Vérification réelle MLflow** : 7 expériences créées, 8 runs préservés, `talentflow-llama31-8b` v1 enregistré en `candidate`, audit PII `clean: true`.

```powershell
# Tests unitaires C5 complets (hors ligne)
.\.venv\Scripts\python.exe -m pytest tests/c5 -v

# Démarrer MLflow local (sans effacer mlflow.db)
.\.venv\Scripts\mlflow.exe server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```

## 9. Fonctionnalités opérationnelles vs en attente des camarades & Décision GO/NO-GO
- **Réellement opérationnelles (C5)** : tracking multi-modules privacy-by-design, capture Git/DVC/dépendances, Model Registry MLflow 3.x avec manifestes JSON & rollback, monitoring 3 couches, gouvernance pré-déploiement, audit PII, guide équipe `docs/C5_MLOPS_TEAM_GUIDE.md`.
- **En attente des camarades** : runs MLflow réels des Modules 2–6 (`C2–C4`), auth JWT commune, alignement port Vite/FastAPI, validation Docker Compose collective.
- **Décision pour la suite (Phase 9 / intégration finale ou extensions)** : **GO**.

---

## 10. Résumé technique autonome destiné à ChatGPT

```markdown
# Reprise PFA TalentFlow AI — C5 (Aymane) — Fin Phase 8 (MLOps global validé)

## État validé sur la branche `aymane`
- **Phases 1, 2, 3, 4, 6, 7 et 8 VALIDÉES** ; **Phase 5 PARTIELLE** (2/8 outils PostgreSQL connectés en réel, 6/8 prêts via `HttpToolAdapter`/`CallableToolAdapter` en attente de C2–C4/M6/M8).
- **MLOps global (Module 9 — Phase 8)** :
  - `mlops/config.py` & `mlops/tracking.py` : 7 expériences MLflow canoniques créées dans `mlflow.db` (`TalentFlow-C5-LLM`, `TalentFlow-C5-Agent`, `TalentFlow-Search`, `TalentFlow-CV-Analysis`, `TalentFlow-Matching`, `TalentFlow-Recommendation`, `TalentFlow-Interview`), 8 runs réels préservés, `log_module_experiment()` privacy-by-design avec capture auto Git + DVC local (`dvc.lock`/`raw.dvc`) + versions des dépendances.
  - `mlops/registry.py` : `ModelRegistryManager` sur MLflow 3.19.0 Aliases (`candidate`, `validated`, `deployed`, `previous_deployed`, `archived`, `rollback()`), manifestes JSON légers sans dupliquer les poids Llama (`reports/c5/manifests/talentflow-llama31-8b_v3_threads6.json` enregistré comme `talentflow-llama31-8b` v1 `candidate`).
  - `mlops/governance.py` : `evaluate_governance_gate()` (bloque toute promotion sans reproductibilité, seuils, confidentialité ET validation humaine explicite) + `audit_directory_for_pii_and_secrets()` (`13` fichiers scannés, `0` fuite).
  - `mlops/monitoring.py` : monitoring séparé en 3 couches (technique, qualité IA, évaluation métier avec `insufficient_data` honnête sous 100 échantillons).
  - `docs/C5_MLOPS_TEAM_GUIDE.md` : guide complet pour l'équipe.
- **Tests** : **130 / 130 tests unitaires C5 réussis** (`pytest tests/c5 -v`, 100 % mockés).
- **Contraintes & points ouverts** : auth provisoire `X-Recruiter-Id` à remplacer par le JWT commun en production ; alignement port Vite `8001` vs `8000` et reprise `session_id` à coordonner avec Saad ; extensions Audio (Phase 10) et Image (Phase 11) non commencées.
```
