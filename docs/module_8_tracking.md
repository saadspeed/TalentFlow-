# Module 8 — Suivi réel du recrutement

## 1. Migration PostgreSQL non destructive
Fichier : `database/migrations/002_recruitment_tracking.sql`

- **`applications`** : `application_id` (`TEXT PRIMARY KEY`, séquence `applications_id_seq`), `candidate_id` (`FK -> candidates`), `job_id` (`FK -> job_offers`), `stage` (`received`, `prescreening`, `hr_interview`, `tech_interview`, `decision`), `created_at`, `updated_at`, contrainte `UNIQUE (candidate_id, job_id)`.
- **`application_stage_history`** : `history_id` (`BIGINT IDENTITY PRIMARY KEY`), `application_id` (`FK -> applications ON DELETE CASCADE`), `previous_stage`, `new_stage`, `changed_at`.
- Index sur `job_id`, `candidate_id`, `stage` et `(application_id, changed_at)`.

## 2. Endpoints FastAPI (`backend/routers/tracking.py`)
- `GET /api/tracking` : liste des candidatures avec filtres `job_id`, `stage`, `search`, `limit`, `offset`.
- `POST /api/tracking` : associe un candidat existant à une offre existante (`201 Created`, étape initiale `received`, `404` si inexistant, `409` si doublon).
- `GET /api/tracking/{application_id}` : détail d'une candidature.
- `PATCH /api/tracking/{application_id}` : changement d'étape et insertion dans `application_stage_history` dans une seule transaction.
- `GET /api/tracking/{application_id}/history` : historique chronologique des transitions.

## 3. Commandes PowerShell
```powershell
uvicorn backend.main:app --reload --port 8001
cd frontend
npm run dev
```

Tests :
```powershell
pytest tests/test_tracking.py -v
cd frontend
npm.cmd run lint
npm.cmd run build
```
