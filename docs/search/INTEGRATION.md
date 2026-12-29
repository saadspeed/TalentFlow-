# Guide d'intégration inter-modules — Module 2

Ce module n'a modifié aucun fichier appartenant aux autres camarades.

## 1. Intégration dans `backend/main.py` (Responsable d'intégration)

Ajouter deux lignes dans `backend/main.py` :

```python
from backend.routers.search import router as search_router

app.include_router(search_router)
```

## 2. Frontend React — Saad

Le router `backend/routers/search.py` expose directement `POST /api/search` au format exact attendu par `frontend/src/pages/Search.jsx` et `frontend/src/services/api.js` :
- champ `relevance_score` (adapté depuis le score hybride interne),
- champ `explanation`,
- champ `matched_skills`,
- champ `category`.

## 3. Profils structurés — Yassir (Module 3)

Lorsque les profils enrichis seront disponibles, les déposer au format JSON dans `data/processed/resumes/candidates_enriched.json` (ou définir `TALENTFLOW_ENRICHED_PROFILES`) avec les clés optionnelles :

```json
[
  {
    "candidate_id": "cand_00001",
    "skills": ["Python", "SQL"],
    "years_experience": 4,
    "education": ["Master Informatique"],
    "job_titles": ["Développeur Backend"]
  }
]
```

Les informations absentes restent nulles ou vides et ne sont jamais inventées.

## 4. Encodeur partagé — Reda (Module 4 Matching)

Reda peut réutiliser exactement le même modèle `intfloat/multilingual-e5-base` (dimension 768) sans le recharger en mémoire :

```python
from src.search import get_shared_embedding_engine

encoder = get_shared_embedding_engine()
query_vec = encoder.encode_queries(["Offre Développeur Python"])
cv_vecs = encoder.encode_passages(["CV candidat..."])
```

## 5. Assistant LLM — Ayman (Module 5)

Ayman peut appeler directement la fonction du Contrat C :

```python
from src.search import search_candidates

res = search_candidates(query="Profil Data Scientist NLP", filters=None, top_k=5)
```
