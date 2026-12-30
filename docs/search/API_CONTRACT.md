# Contrats API — Module 2 (Recherche intelligente NLP)

## 1. Fonction Python obligatoire (Contrat C)

Importable depuis `src.search` :

```python
from src.search import search_candidates

result = search_candidates(
    query="Développeur Python avec SQL",
    filters={"category": "INFORMATION_TECHNOLOGY"},  # optionnel
    top_k=5,
)
```

Réponse JSON stricte :

```json
{
  "query": "Développeur Python avec SQL",
  "results": [
    {
      "candidate_id": "cand_00142",
      "score": 0.9123
    }
  ]
}
```

## 2. Endpoint FastAPI (`POST /api/search`)

Défini dans `backend/routers/search.py` (`APIRouter`).

### Requête

```json
{
  "query": "Développeur Python avec SQL",
  "category": "INFORMATION_TECHNOLOGY",
  "limit": 10
}
```

Champs optionnels supplémentaires (compatibilité module 3) :
- `mode`: `"hybrid"` (défaut), `"bm25"` ou `"semantic"`
- `alpha`: poids sémantique entre `0.0` et `1.0` (défaut harmonisé : `0.85`)
- `skills`: liste de compétences filtrantes (correspondance stricte avec frontières de tokens)
- `min_years_experience`: nombre minimal d'années d'expérience
- `education`: mot-clé de formation
- `job_title`: intitulé de métier

> **Note sur les scores :** les valeurs `score` (Contrat C) et `relevance_score` (API Frontend) sont des **scores de classement relatifs** calculés par fusion normalisée entre BM25 et similarité cosinus E5. Ils **ne sont pas** des probabilités calibrées d'embauche ou d'adéquation.
> En mode lexical (`bm25`), les candidats sans aucune correspondance (`score <= 0`) ne sont pas retournés.
> `matched_skills` contient uniquement les compétences demandées réellement présentes et attestées chez le candidat (les compétences niées ou prévues en formation future sont exclues, sans remplissage artificiel).

### Réponse `200 OK` (adaptée au contrat `frontend/API_CONTRACTS.md`)

```json
{
  "query": "Développeur Python avec SQL",
  "total": 10,
  "results": [
    {
      "candidate_id": "cand_00142",
      "category": "INFORMATION_TECHNOLOGY",
      "relevance_score": 0.9123,
      "explanation": "Correspondance sur les compétences : Python, SQL. Forte proximité sémantique (embeddings multilingues E5).",
      "matched_skills": ["Python", "SQL", "FastAPI"]
    }
  ]
}
```

### Codes d'erreur gérés

| Code HTTP | Situation |
|---|---|
| `422` | Requête vide, invalide ou `limit` hors `[1, 100]` |
| `503` | Index FAISS non construit, modèle E5 indisponible ou corpus absent |
| `500` | Erreur interne inattendue |
