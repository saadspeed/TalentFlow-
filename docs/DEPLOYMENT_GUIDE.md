# TalentFlow AI — Guide de déploiement collectif (Windows & Linux/Docker)

> **Dernière mise à jour** : 1er janvier 2027  
> **Branche de référence** : `integration/c5-final` (synchronisée avec `origin/main` `7b490df`, PR #9 incluse)  
> **Modèle LLM obligatoire** : `llama3.1:8b` (Q4_K_M via Ollama)

---

## 1. Prérequis matériels et logiciels

| Environnement | CPU / RAM | Disque | Logiciels requis |
| --- | --- | --- | --- |
| **Développement local (Windows/Linux)** | Intel i5 (4 cœurs+) / **16 Go RAM** | **~12 Go libres** | Python `3.13`, Node.js `20+`, Docker Desktop, Ollama, Tesseract OCR |
| **Serveur collectif Docker (recommandé)** | 4–8 vCPU / **16–24 Go RAM** (ou GPU NVIDIA optionnel pour Ollama) | **~20 Go libres** | Docker Engine + Docker Compose v2 |

---

## 2. Variables d'environnement (sans secrets dans Git)

Copier `.env.example` (et `.env.c5.example` pour C5) vers `.env` :

```env
# PostgreSQL 16 (partagé)
POSTGRES_USER=talentflow
POSTGRES_PASSWORD=CHANGE_ME
POSTGRES_DB=talentflow_db
POSTGRES_PORT=5433
# Local Windows :
DATABASE_URL=postgresql://talentflow:CHANGE_ME@127.0.0.1:5433/talentflow_db
# Docker Compose :
# DATABASE_URL=postgresql://talentflow:CHANGE_ME@postgres:5432/talentflow_db

# LLM Ollama (unique modèle partagé Modules 6 & 7)
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:8b
# Local Windows :
OLLAMA_BASE_URL=http://127.0.0.1:11434
# Docker Compose :
# OLLAMA_BASE_URL=http://ollama:11434
LLM_TIMEOUT_SECONDS=240
LLM_KEEP_ALIVE=15m

# Assistant C5 & découverte automatique des 8 outils
# Local Windows :
TALENTFLOW_INTERNAL_API_URL=http://127.0.0.1:8001
# Docker Compose :
# TALENTFLOW_INTERNAL_API_URL=http://backend:8000
TALENTFLOW_ENABLED_HTTP_TOOLS=
TALENTFLOW_HTTP_TIMEOUT=30.0
TALENTFLOW_HTTP_PROBE_TIMEOUT=2.0

# Sécurité (obligatoire en production)
MLOPS_ENVIRONMENT=development
ASSISTANT_API_TOKEN=
CORS_ALLOW_ORIGINS=http://127.0.0.1:5173,http://localhost:5173

# Recherche (C2) & Matching (C4)
TALENTFLOW_SEARCH_MODELS_DIR=models/search
TALENTFLOW_MATCHING_CACHE_DIR=models/matching_cache
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1

# MLOps / MLflow (local uniquement)
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

> **Important Docker** : ne jamais utiliser `localhost` ou `127.0.0.1` pour communiquer entre conteneurs — utiliser les noms de services Docker (`postgres:5432`, `ollama:11434`, `mlflow:5000`, `backend:8000`).

---

## 3. Démarrage local (Windows / Développement)

```powershell
# 1. PostgreSQL via Docker (sans réinitialiser les données)
docker compose up -d postgres

# 2. Appliquer les migrations additives (idempotentes)
.\.venv\Scripts\python.exe scripts\c5_apply_additive_migrations.py

# 3. Exporter les profils enrichis C3 (requis par Reda C4)
.\.venv\Scripts\python.exe -m src.cv_analysis.export

# 4. Construire ou mettre à jour l'index FAISS de Bilal (une fois après pull 6b87c86)
.\.venv\Scripts\python.exe -m scripts.search.build_index --chunk-mode head --batch-size 32

# 5. Vérifier Ollama et Llama 3.1 8B
ollama list   # doit afficher llama3.1:8b

# 6. Démarrer MLflow local (optionnel mais recommandé pour Module 9)
.\.venv\Scripts\mlflow.exe server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

# 7. Démarrer le backend FastAPI (8 routeurs)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001

# 8. Démarrer le frontend React + Vite
cd frontend
npm install
npm run dev
```

Accès :
- **Interface React** : `http://localhost:5173` (Assistant IA : `/assistant`)
- **API OpenAPI** : `http://127.0.0.1:8001/docs`
- **MLflow UI** : `http://127.0.0.1:5000`

---

## 4. Intégration Docker Compose (validation & ordre de démarrage)

```powershell
# Vérifier la fusion des fichiers Compose
docker compose -f docker-compose.yml -f docker-compose.c5.yml config --quiet
```

Ordre recommandé des services avec healthchecks :
1. **`postgres`** (PostgreSQL 16, volume persistant `pgdata`)
2. **`ollama`** (volume persistant `/root/.ollama` pour `llama3.1:8b`)
3. **`mlflow`** (`ghcr.io/mlflow/mlflow:v3.1.0`, volume persistant pour `mlflow.db` et `mlartifacts`)
4. **`backend`** (Python 3.13 + `torch` CPU + `tesseract-ocr` + `tesseract-ocr-fra` + volumes persistants pour `models/search`, `models/matching_cache`, `~/.cache/huggingface`)
5. **`frontend`** (build Vite `dist/` servi via Nginx/reverse-proxy avec HTTPS pour activer le **microphone navigateur** à distance)

> **Microphone distant** : les navigateurs exigent **HTTPS** (sauf sur `localhost` / `127.0.0.1`) pour autoriser `navigator.mediaDevices.getUserMedia()`.

---

## 5. Sécurité avant mise en production

- Ne jamais exposer PostgreSQL (`5432`), Ollama (`11434`) ni MLflow (`5000`) publiquement sans pare-feu / authentification.
- Définir `MLOPS_ENVIRONMENT=production` et un `ASSISTANT_API_TOKEN` fort (remplacé à terme par le JWT commun de l'équipe).
- La décision finale de recrutement appartient toujours au recruteur humain.
