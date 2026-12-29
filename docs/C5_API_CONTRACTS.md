# TalentFlow AI — Contrats des outils et API C5

> **Source de verite logicielle** : `src/assistant/tool_contracts.py` (reexporte par `src/assistant/tool_validation.py` et `mlops/benchmarks/tool_schemas.py`).

## 1. Conventions globales

- **Format des identifiants** :
  - Candidat : `^cand_[0-9]{5}$` (ex. `cand_00001`).
  - Offre d'emploi : `^job_[0-9]{5}$` (ex. `job_00001`).
- **Validation stricte** : `extra="forbid"`, `strict=True`, `str_strip_whitespace=True`. Tout champ invente ou non conforme est rejete.
- **Normalisation sure des quantites** : les chaines composees uniquement de chiffres (`"5"`) sont converties en `int` pour `top_k` et `number_of_questions`. Les booleens, flottants, negatives et valeurs `<= 0` sont rejetes.
- **Limites de securite** :
  - `query` : `1 <= len <= 500` caracteres (apres `.strip()`).
  - `top_k` : `1 <= top_k <= 100`.
  - `number_of_questions` : `1 <= number_of_questions <= 50`.
- **Enveloppe de retour standardisee (`ToolResult`)** :
```json
{
  "tool_name": "get_job",
  "status": "ok | unavailable | not_found | validation_error | error",
  "data": {},
  "message": "Description concise sans donnees sensibles",
  "error_code": null,
  "sources": [{ "type": "job", "id": "job_00001" }]
}
```
- **Outil indisponible** : retourne `status: "unavailable"` sans inventer de donnees. L'assistant doit informer explicitement le recruteur.

---

## 2. Contrats des 8 outils de l'assistant

| # | Outil | Module | Parametres canoniques C5 | Endpoint cible (`frontend/API_CONTRACTS.md`) | Statut contractuel |
|---|---|---|---|---|---|
| 1 | `search_candidates` | Mod 2 — Recherche | `query: str` (req), `filters: dict` (req, `{}` si aucun), `top_k: int` (req, 1..100) | `POST /api/search` (`{query, category, limit}`) | **A valider en equipe** |
| 2 | `analyze_cv` | Mod 3 — Analyse CV | `candidate_id: str` (req, `cand_XXXXX`) | `GET /api/candidates/{candidate_id}/analysis` | Confirme |
| 3 | `match_candidate` | Mod 4 — Matching | `candidate_id: str` (req), `job_id: str` (req) | `POST /api/matching` (`{job_id, candidate_id}`) | Confirme |
| 4 | `recommend_candidates` | Mod 5 — Recommandation | `job_id: str` (req), `top_k: int` (req, 1..100) | `GET /api/recommendations/{job_id}?limit={top_k}` | Confirme (mapping `top_k -> limit`) |
| 5 | `generate_interview` | Mod 6 — Entretiens | `candidate_id: str` (req), `job_id: str` (req), `number_of_questions: int` (req, 1..50) | `POST /api/interviews/generate` (`{job_id, candidate_id, interview_type}`) | **A valider en equipe** |
| 6 | `get_job` | Mod 1 — Offres | `job_id: str` (req) | `GET /api/jobs/{job_id}` | Confirme |
| 7 | `list_jobs` | Mod 1 — Offres | `{}` (aucun argument) | `GET /api/jobs` | Confirme |
| 8 | `get_recruitment_status` | Mod 8 — Suivi | `job_id: str` (req) | `GET /api/tracking?job_id={job_id}` | **A valider en equipe** |

### Points d'harmonisation documentes

1. **`search_candidates` (`filters` + `top_k` vs `category` + `limit`)** — *A valider en equipe* :
   - L'assistant conserve `{query, filters, top_k}` (plus expressif pour les requetes en langage naturel).
   - L'adaptateur C5 traduira `filters.get("category") -> category` et `top_k -> limit` vers `POST /api/search`.
2. **`generate_interview` (`number_of_questions` vs `interview_type`)** — *A valider en equipe* :
   - L'assistant conserve `{candidate_id, job_id, number_of_questions}`.
   - L'adaptateur C5 transmettra `number_of_questions` (et `interview_type="technique"` par defaut tant que le module 6 n'exige pas un autre parametre).
3. **`get_recruitment_status` (`BENCH_059` et `BENCH_060` dans `test.json`)** — *Resolution contractuelle* :
   - Les scenarios reserves `BENCH_059` et `BENCH_060` attendent `get_recruitment_status(job_id=...)`.
   - `frontend/API_CONTRACTS.md` (Section 8) confirme l'existence du contrat `GET /api/tracking?job_id=...`.
   - L'outil a donc ete ajoute a la source de verite unique `tool_contracts.py` (schema Ollama + validateur Pydantic) **sans modifier `test.json`** (SHA-256 inchange : `1099d32cd6629e308b6e2e0b5bc6d4a5ffae3bf5f37b4de6b16c6bfe3b2b1dc3`).

---

## 3. Contrat API de l'Assistant IA (Module 7 — Phase 7)

Compatible avec `frontend/src/pages/Assistant.jsx` et `frontend/src/services/api.js` :

### `POST /api/assistant/chat`
- **Requete** :
```json
{
  "message": "Quels profils Python sont disponibles ?",
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ],
  "session_id": "optionnel"
}
```
- **Reponse (200)** :
```json
{
  "reply": "Voici les profils identifies...",
  "sources": [{ "type": "candidate", "id": "cand_00142" }],
  "tool_calls_used": ["search_candidates"],
  "model": "llama3.1:8b"
}
```

### `GET /api/assistant/health`
- **Reponse (200)** :
```json
{
  "status": "ready | degraded | error",
  "ollama_available": true,
  "model": "llama3.1:8b",
  "model_installed": true
}
```
