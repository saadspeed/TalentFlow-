# Guide MLOps commun — TalentFlow AI (Module 9 — C5)

Ce guide explique à chaque membre de l'équipe (C1–C5) comment utiliser l'infrastructure MLOps partagée (`mlops/`) pour rendre ses expérimentations **traçables, reproductibles, conformes à la confidentialité et intégrables** dans TalentFlow AI.

> **Important** : tous les extraits de code ci-dessous sont des **exemples techniques illustratifs** (aucune métrique réelle des modules C2–C4 n'est inventée).

---

## 1. Expériences MLflow canoniques

| Module | Clé `module` | Expérience MLflow | Métriques autorisées (proposées / réelles) |
|---|---|---|---|
| Module 2 — Recherche | `search` | `TalentFlow-Search` | `mrr_at_10`, `ndcg_at_10`, `recall_at_k`, `precision_at_k`, `latency_seconds`, `query_count`, `error_rate` *(proposées)* |
| Module 3 — Analyse CV | `cv_analysis` | `TalentFlow-CV-Analysis` | `entity_f1`, `skill_extraction_f1`, `esco_mapping_accuracy`, `parse_success_rate`, `latency_seconds`, `error_rate` *(proposées)* |
| Module 4 — Matching | `matching` | `TalentFlow-Matching` | `spearman_correlation`, `mae`, `rmse`, `auc_roc`, `f1_score`, `latency_seconds`, `error_rate` *(proposées)* |
| Module 5 — Recommandation | `recommendation` | `TalentFlow-Recommendation` | `map_at_k`, `ndcg_at_5`, `hit_rate_at_k`, `diversity_score`, `latency_seconds`, `error_rate` *(proposées)* |
| Module 6 — Entretiens | `interview` | `TalentFlow-Interview` | `question_relevance_score`, `rubric_completeness_score`, `latency_seconds`, `output_tokens`, `error_rate` *(proposées)* |
| Module 7 — LLM (C5) | `llm` | `TalentFlow-C5-LLM` | Métriques benchmark réellement calculées (Phase 3) |
| Module 7 — Agent (C5) | `agent` | `TalentFlow-C5-Agent` | Métriques runtime réellement calculées (Phases 4 & 7) |

---

## 2. Enregistrer une expérimentation (Exemple illustratif)

```python
# EXEMPLE ILLUSTRATIF — Module 2 (Recherche)
from mlops.tracking import get_tracking_manager

tracker = get_tracking_manager()
result = tracker.log_module_experiment(
    module="search",
    model_name="bge-m3-biencoder",
    model_version="v0.1.0",
    metrics={
        "mrr_at_10": 0.78,
        "ndcg_at_10": 0.81,
        "latency_seconds": 0.14,
        "error_rate": 0.0,
    },
    hyperparameters={
        "top_k": 10,
        "embedding_dim": 1024,
        "normalize_embeddings": True,
    },
    dataset_version="resumes_clean_v1",
    dataset_sha256="<sha256_de_votre_split>",
    validation_status="candidate",
)
print(result)  # {"tracked": True, "run_id": "...", "experiment": "TalentFlow-Search", "error": None}
```

### Ce qui est capturé automatiquement par `TrackingManager`
- Commit Git exact (`git_commit`) et état propre/modifié (`git_dirty`).
- Hashes DVC locaux (`dvc_raw_md5`, `dvc_processed_md5` lus depuis `data/raw.dvc` et `dvc.lock` — **DVC local uniquement**).
- Versions exactes des dépendances installées (`dependency_versions`).
- Date UTC d'évaluation (`evaluation_date_utc`).
- Tags obligatoires de confidentialité (`personal_data_logged=false`, `prompts_logged=false`, `responses_logged=false`).

### Règles strictes de confidentialité
- **INTERDIT** dans MLflow : textes de CV, noms de candidats, emails, téléphones, prompts, réponses générées, historiques conversationnels, mots de passe, tokens ou secrets.
- `TrackingManager` rejette automatiquement toute métrique hors liste blanche et tout hyperparamètre dont la clé contient un terme sensible (`prompt`, `resume`, `email`, `password`, `secret`, `token`, etc.).

---

## 3. Soumettre un modèle à la validation et au Model Registry (Exemple illustratif)

Processus obligatoire avant toute promotion :
1. Enregistrer le run dans MLflow (`log_module_experiment`).
2. Vérifier la reproductibilité (commit Git, hash dataset, hyperparamètres, seed).
3. Évaluer les seuils techniques, qualité IA et confidentialité via `evaluate_governance_gate()`.
4. Obtenir une **validation humaine explicite** (`human_approved=True`, `approved_by="<nom>"`).
5. Enregistrer le manifeste dans `ModelRegistryManager` (`candidate` → `validated` → `deployed`).
6. En cas d'incident, revenir immédiatement à la version précédente via `registry.rollback("<registered_name>")`.

```python
# EXEMPLE ILLUSTRATIF — Enregistrement d'un manifeste et promotion
from mlops.governance import evaluate_governance_gate
from mlops.registry import ModelManifest, ModelRegistryManager

registry = ModelRegistryManager()
manifest = ModelManifest(
    registered_name="talentflow-search-biencoder",
    model_version_tag="v1.0.0",
    module="search",
    runtime_provider="sentence-transformers",
    model_identifier="BAAI/bge-m3",
    git_commit="<git_sha>",
    dataset_sha256="<dataset_sha256>",
    evaluation_run_id="<mlflow_run_id>",
    metrics_summary={"mrr_at_10": 0.78},
)
reg = registry.register_candidate(manifest)
```

---

## 4. Intégrer un modèle dans l'Assistant IA (C5)

Une fois votre endpoint FastAPI (ou fonction Python) livré et testé, il suffit de l'enregistrer dans `AdapterRegistry` (`src/assistant/adapters/registry.py`) en suivant les contrats documentés dans `docs/C5_TEAM_INTEGRATION_INTERFACES.md`.
