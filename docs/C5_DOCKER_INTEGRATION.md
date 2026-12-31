# TalentFlow AI — Integration Docker et portabilite C5

## 1. Deux modes d'execution supportes sans changer le code

Le code C5 (`src/assistant/config.py`, `mlops/config.py`) ne contient aucun chemin Windows absolu ni aucune adresse `localhost` figee dans la logique metier. Toutes les connexions sont pilotees par variables d'environnement (voir `.env.c5.example`).

| Variable | Developpement Windows | Integration Docker Compose |
|---|---|---|
| `DATABASE_URL` | `postgresql://talentflow:***@127.0.0.1:5433/talentflow_db` | `postgresql://talentflow:***@postgres:5432/talentflow_db` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | `http://ollama:11434` *(ou URL serveur distant)* |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | `http://mlflow:5000` |
| `LLM_MODEL` | Modele selectionne en Phase 3 | Identique via env |
| `LLM_TIMEOUT` | `180.0` | `180.0` (ajustable selon materiel) |
| `MLFLOW_TRACKING_ENABLED` | `true` | `true` |

## 2. Architecture Docker proposee (`docker-compose.c5.yml`)

Pour ne pas modifier unilateralement le `docker-compose.yml` partage de l'equipe, un fichier d'overlay **`docker-compose.c5.yml`** est fourni :

```bash
docker compose -f docker-compose.yml -f docker-compose.c5.yml config
docker compose -f docker-compose.yml -f docker-compose.c5.yml up -d
```

### Services declares (noms provisoires a valider en equipe)
- `postgres` (herite de `docker-compose.yml`, rattache au reseau interne `talentflow_internal`).
- `ollama` (`ollama/ollama:latest`) : volume persistant `ollama_models:/root/.ollama`, expose uniquement sur le reseau interne `talentflow_internal` (`expose: 11434`), healthcheck `ollama list`.
- `mlflow` (`ghcr.io/mlflow/mlflow:v2.20.2`) : stockage persistant `mlflow_data:/mlflow` (SQLite + artifacts), healthcheck `/health`, port lie a `127.0.0.1:5000` par defaut.

## 3. Securite, fiabilite et points a valider en equipe

- **Protection des secrets** : `.env` est ignore par Git ; seul `.env.c5.example` est versionne.
- **Reseau interne** : Ollama n'est pas expose publiquement (`expose` uniquement) pour eviter tout acces non autorise en deploiement distant.
- **Gestion des services indisponibles** :
  - `LLMManager.health_check()` et `TrackingManager.health_check()` retournent un statut structure (`ready` / `model_missing` / `unavailable` / `error`) avec timeouts bornes.
  - Si MLflow est indisponible, le benchmark sauvegarde neanmoins ses resultats assainis localement dans `reports/c5/benchmarks/` et signale l'echec du tracking.
- **Compatibilite Windows / Linux** : tous les chemins utilisent `pathlib.Path` relatif a `ROOT_DIR`.
- **Points a valider collectivement avant fusion `main`** :
  1. Noms definitifs des services `ollama`, `mlflow`, `backend`, `frontend` dans le `docker-compose.yml` commun.
  2. Port backend unifie (`frontend/vite.config.js` cible actuellement `8001` alors qu'Uvicorn utilise `8000` par defaut) et ajout de `CORSMiddleware` dans `backend/main.py`.
  3. Reproductibilite des dependances : fusionner/aligner `requirements.txt` et `requirements-c5.txt` (en particulier `ftfy` pour `tests/test_preprocessing.py`).
  4. Configuration DVC locale : retirer le chemin personnel `D:\S9\PFA\dvc-storage-test` de `.dvc/config` lors d'un accord d'equipe.
