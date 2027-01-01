# Module 1 — Gestion réelle des offres d'emploi

## 1. Migration PostgreSQL non destructive
Fichier : `database/migrations/001_extend_job_offers.sql`

Colonnes ajoutées à `job_offers` via `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` :
- `location TEXT`
- `contract_type TEXT`
- `status TEXT NOT NULL DEFAULT 'published'` (`CHECK (status IN ('published', 'closed', 'archived'))`)
- `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`
- `updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`
- Séquence `job_offers_id_seq` initialisée au-delà de `job_00849` pour générer les `job_id` de façon atomique et sûre en concurrence.

Les **849 offres initiales** sont intégralement conservées.

## 2. Endpoints FastAPI (`backend/routers/jobs.py`)
- `GET /api/jobs` : liste paginée avec filtres optionnels `status` et `search` (`{ total, limit, offset, data }`).
- `GET /api/jobs/{job_id}` : détail complet d'une offre (`404` si absente).
- `POST /api/jobs` : création d'une offre (`201 Created`) avec génération atomique de `job_id` et calcul de `description_length`.
- `PUT /api/jobs/{job_id}` : mise à jour complète d'une offre (`404` si absente).
- `PATCH /api/jobs/{job_id}/status` : changement de statut (`published`, `closed`, `archived`).

## 3. Commandes PowerShell

### Appliquer la migration (si nouvelle base)
```powershell
python -c "from pathlib import Path; from backend.database import get_connection; sql = Path('database/migrations/001_extend_job_offers.sql').read_text(encoding='utf-8'); conn = get_connection(); cur = conn.cursor(); cur.execute(sql); conn.commit(); conn.close()"
```

### Lancer le backend FastAPI
```powershell
uvicorn backend.main:app --reload --port 8000
```

### Lancer le frontend React
```powershell
cd frontend
npm run dev
```

### Exécuter les tests
```powershell
pytest tests/test_jobs.py -v
cd frontend
npm run lint
npm run build
```
