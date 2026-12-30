# Module 2 — Moteur de recherche intelligente NLP (TalentFlow AI)

Responsable : **Bilal El Mouden** (Camarade 2)
Modèle commun de l'équipe : `intfloat/multilingual-e5-base` (dimension 768)

## Architecture

```text
src/search/
├── __init__.py          # Interface publique (search_candidates, get_shared_embedding_engine...)
├── config.py            # Configuration centralisée et chemins relatifs
├── schemas.py           # Schémas Pydantic (Contrat C, API Frontend, profils module 3)
├── data_loader.py       # Chargement resumes_clean.csv / PostgreSQL (lecture seule) / module 3
├── text_processing.py   # Normalisation & tokenisation préservant C++, C#, .NET, Node.js...
├── bm25_engine.py       # Recherche lexicale BM25Okapi
├── embedding_engine.py  # Encodeur partagé intfloat/multilingual-e5-base + chunking
├── faiss_index.py       # Indexation faiss.IndexFlatIP, sauvegarde, mapping, staleness
├── fusion.py            # Fusion hybride pondérée & Reciprocal Rank Fusion (RRF)
├── filters.py           # Filtres structurés (catégorie + hooks module 3)
├── explanation.py       # Explications factuelles et vérifiables
├── evaluation.py        # Precision@K, Recall@K, MRR, NDCG@K, latences
└── search_service.py    # Orchestration hybride & search_candidates()

backend/routers/search.py     # Router FastAPI POST /api/search
scripts/search/build_index.py # Construction des artefacts FAISS locaux
scripts/search/evaluate_search.py # Évaluation comparative & gabarit d'annotation
scripts/search/demo_search.py # Démonstration CLI
```

## Installation (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-search.txt
```

## Construction de l'index FAISS

Les artefacts locaux (`models/search/faiss.index`, `embeddings.npy`, `mapping.json`, `metadata.json`) ne sont **jamais** publiés sur GitHub. Ils sont générés localement :

```powershell
python -m scripts.search.build_index --local-files-only
```

## Démonstration rapide

```powershell
python -m scripts.search.demo_search --query "Développeur Python avec SQL" --top-k 5
```

## Évaluation

```powershell
python -m scripts.search.evaluate_search
```

## Tests automatisés

```powershell
python -m pytest tests/search -v
```
