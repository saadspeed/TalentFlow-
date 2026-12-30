# Module 6 — Génération intelligente d'entretiens RH avec LLM

## 1. Architecture & Modèle LLM
- Flux : `React (Interviews.jsx) → FastAPI (/api/interviews) → InterviewLLMService → Ollama (local) → JSON validé (Pydantic) → PostgreSQL (generated_interviews)`.
- Modèle local utilisé : **`qwen2.5:7b`** (déjà installé dans Ollama `0.40.26`, 4.7 GB).
  - Si la RAM disponible est limitée ou pour accélérer l'inférence, vous pouvez installer `qwen2.5:3b` via `ollama pull qwen2.5:3b` et définir `LLM_MODEL=qwen2.5:3b` dans `.env`.
- Fournisseur configurable sans toucher au frontend via `.env` : `LLM_PROVIDER` (`ollama` ou `openai_compatible`), `OLLAMA_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`.

## 2. Migration PostgreSQL
Fichier : `database/migrations/003_interviews.sql`
- Table `generated_interviews` (`interview_id`, `job_id`, `candidate_id`, `interview_type`, `language`, `question_count`, `questions_json` JSONB, `model_name`, `created_at`).
- Séquence `generated_interviews_id_seq` et index sur `job_id`, `candidate_id`, `created_at DESC`.

## 3. Endpoints FastAPI (`backend/routers/interviews.py`)
- `GET /api/interviews/health` : état du fournisseur LLM (sans exposer de secrets).
- `POST /api/interviews/generate` : génère l'entretien via le LLM à partir du contexte réel en base et le sauvegarde (`201 Created`).
- `GET /api/interviews` : historique des entretiens avec filtres `job_id` et `candidate_id`.
- `GET /api/interviews/{interview_id}` : détail d'un entretien sauvegardé.

## 4. Commandes PowerShell
```powershell
# 1. Démarrer Ollama (s'il n'est pas déjà actif en tâche de fond)
ollama serve

# 2. Démarrer FastAPI
uvicorn backend.main:app --reload --port 8001

# 3. Démarrer React
cd frontend
npm run dev

# 4. Lancer les tests & vérifications
pytest tests/test_interviews.py -v
cd frontend
npm.cmd run lint
npm.cmd run build
```
