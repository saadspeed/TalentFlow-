# Protocole d'évaluation humaine — Module 2 (Recherche intelligente NLP)

Ce document décrit la procédure de validation humaine définitive des **30 requêtes FR/EN** définies dans `docs/search/benchmark_queries.json`, sans jamais utiliser les résultats du moteur comme vérité terrain automatique.

## 1. Fichier d'annotation préparé

Emplacement local : `reports/search/annotations_template.csv`

Colonnes :
- `query_id` : identifiant de la requête (`Q01` à `Q30`).
- `query` : texte de la requête (FR ou EN).
- `candidate_id` : identifiant technique anonymisé du CV (ex. `cand_00142`).
- `relevance` : note humaine à saisir :
  - **`0`** — Non pertinent (métier/compétences incompatibles).
  - **`1`** — Partiellement pertinent (domaine proche ou partie des compétences).
  - **`2`** — Très pertinent (correspondance claire sur métier et compétences clés).
- `justification` : explication brève (ex. *"Maîtrise Python, SQL et FastAPI"*).
- `annotation_source` : remplacer `pending_human_annotation` par votre identifiant (ex. `human_bilal` ou `human_team`).

> **Règle d'intégrité :** aucune note n'est pré-remplie automatiquement. Ne publiez jamais de texte intégral de CV dans ce fichier.

## 2. Calcul automatique des métriques définitives

Une fois le CSV annoté manuellement, exécutez :

```powershell
python -m scripts.search.score_human_annotations --annotations reports/search/annotations_template.csv --alpha 0.85
```

Le script calcule et enregistre dans `reports/search/human_evaluation_summary.json` :
- **Recall@5** (critère principal de l'équipe)
- **Precision@5** et **Precision@10**
- **Recall@10**
- **MRR** (Mean Reciprocal Rank)
- **NDCG@10** (gains gradués `0 / 1 / 2`)
- Latences moyenne, médiane et P95
