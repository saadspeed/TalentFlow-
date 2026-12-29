# Scénario de démonstration pour la soutenance — Module 2 (TalentFlow AI)

**Durée estimée :** 3 à 5 minutes
**Environnement :** Windows PowerShell, hors-ligne (cache local Hugging Face + index FAISS local).

---

## Préparation avant la soutenance

```powershell
cd C:\Users\bilal\TalentFlow-
.venv\Scripts\Activate.ps1
$env:HF_HUB_OFFLINE = "1"
```

Vérifier que les artefacts locaux sont présents (`models/search/`) :
- `faiss.index` (8,13 Mo, `2 647` vecteurs, dimension `768`)
- `embeddings.npy` (8,13 Mo)
- `mapping.json` (453 Ko)
- `metadata.json` (version de schéma, modèle, SHA-256 corpus)

---

## Étape 1 — Preuve des tests automatisés (20 s)

```powershell
python -m pytest tests/search -v -p no:faulthandler
```
*Résultat attendu :* `16 passed` (tokenisation technique, BM25, E5, FAISS, fusion hybride, filtres, Contrat C, FastAPI TestClient, métriques IR).

---

## Étape 2 — Démonstration comparative BM25 vs Sémantique E5 vs Hybride (1 min)

```powershell
python -m scripts.search.demo_search --query "Développeur Python avec SQL et expérience backend" --top-k 5 --local-files-only
```

Points à souligner à l'oral :
1. **BM25Okapi** : recherche lexicale rapide avec préservation de `C++`, `C#`, `.NET`, `Node.js`, `Power BI`.
2. **E5 + FAISS** : comprend le français même face à des CV majoritairement en anglais (`Proxy Hit@5 = 1.00`).
3. **Hybride** : fusionne les deux scores normalisés et produit une explication factuelle (`matched_skills`).
4. **Contrat C** : format minimal `{"query": ..., "results": [{"candidate_id": ..., "score": ...}]}` prêt pour l'assistant LLM d'Ayman.

---

## Étape 3 — Démonstration avec filtre de catégorie (30 s)

```powershell
python -m scripts.search.demo_search --query "Data Scientist NLP machine learning" --category DATA_SCIENCE --top-k 5 --local-files-only
```

---

## Étape 4 — Démonstration de l'API FastAPI isolée (30 s)

```powershell
python -c "from fastapi import FastAPI; from fastapi.testclient import TestClient; from backend.routers.search import router; app = FastAPI(); app.include_router(router); c = TestClient(app); r = c.post('/api/search', json={'query': 'Développeur Python SQL', 'category': 'INFORMATION_TECHNOLOGY', 'limit': 3}); print(r.status_code, r.json())"
```
*Points clés :* `POST /api/search` retourne directement `relevance_score`, `explanation` et `matched_skills` au format exact attendu par `frontend/src/pages/Search.jsx` (Saad).

---

## Étape 5 — Résultats scientifiques et limites (1 min)

Ouvrir `notebooks/02_intelligent_search.ipynb` (entièrement exécuté) et les graphiques `reports/search/` :
- `alpha_sweep_validation.png`
- `methods_comparison_test.png`
- `latency_comparison.png`

Rappeler avec rigueur :
- Les résultats actuels sont une **évaluation indirecte provisoire** par catégorie (`indirect_category_proxy`).
- Le protocole d'annotation humaine (`docs/search/HUMAN_EVALUATION.md`, `reports/search/annotations_template.csv` — 150 paires vierges) est prêt pour la vérité terrain définitive (`Recall@5`).
- Le chunking complet (`448/64`, 9 267 segments) améliore `Proxy P@5` (`0.2353 → 0.2471`) et `MRR` (`0.5265 → 0.5412`) sur l'échantillon stratifié de 48 CV longs (overlap Top-5 de `69,41 %`), avec un surcoût CPU de `6,4×` (recommandé sur GPU en production).
