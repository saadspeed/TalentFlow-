# Évaluation scientifique — Module 2 (Recherche intelligente NLP)

> **Statut :** Évaluation indirecte provisoire (`indirect_category_proxy`) — **validation humaine nécessaire** pour une évaluation scientifique définitive (`Recall@5`, `Precision@K`, `MRR`, `NDCG@10`).

## 1. Protocole

- **Corpus :** `2 647` CV nettoyés (`data/processed/resumes/resumes_clean.csv`).
- **Index vectoriel :** `faiss.IndexFlatIP`, `2 647` vecteurs, dimension `768`, modèle `intfloat/multilingual-e5-base`, normalisation L2, `float32`.
- **Jeu de requêtes :** `30` requêtes diversifiées FR/EN définies dans `docs/search/benchmark_queries.json` :
  - **Split Validation (`val`) :** `10` requêtes (sélection de `alpha`).
  - **Split Test (`test`) :** `20` requêtes (comparaison finale hors réglage).
- **Méthode provisoire :** en l'absence d'annotations humaines complètes, la pertinence approximative est mesurée par la cohérence entre la catégorie du CV retourné et les catégories attendues de la requête.
- **Vérité terrain humaine préparée :** `reports/search/annotations_template.csv` (colonnes `query_id`, `query`, `candidate_id`, `relevance`, `justification`, `annotation_source`), **vierge de tout label automatique**.

## 2. Temps de construction des index

| Étape | Valeur mesurée |
|---|---:|
| Chargement & analyse tokenizer E5 | 8,3 s |
| Longueur médiane / moyenne / P95 / max (tokens) | 1 156 / 1 219,5 / 2 153,8 / 7 970 |
| CV dépassant 512 tokens | **2 389 / 2 647 (90,25 %)** |
| Génération des embeddings E5 (CPU, `max_seq_length=256`, `chunk_mode=head`) | **368,24 s** |
| Construction de l'index `faiss.IndexFlatIP` | **0,0119 s (11,9 ms)** |
| Taille totale des artefacts (`models/search/`) | **16 717 419 octets (15,94 Mo)** |

Détail des artefacts locaux :
- `faiss.index` : `8 131 629` octets
- `embeddings.npy` : `8 131 712` octets
- `mapping.json` : `453 225` octets
- `metadata.json` : `853` octets

## 3. Sélection de `alpha` sur le split Validation (`val`, 10 requêtes)

| `alpha` (poids E5) | Proxy P@5 | Proxy P@10 | Proxy Hit@5 | Proxy Hit@10 | Proxy MRR |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.42 | 0.46 | 0.80 | 0.90 | 0.5358 |
| 0.25 | 0.44 | 0.45 | 0.70 | 0.90 | 0.5492 |
| 0.50 | 0.56 | 0.50 | 0.80 | 1.00 | 0.7310 |
| 0.65 | 0.62 | 0.55 | 1.00 | 1.00 | 0.8083 |
| 0.75 | 0.64 | 0.56 | 1.00 | 1.00 | **0.8833** |
| **0.85** | **0.66** | 0.55 | **1.00** | **1.00** | 0.8333 |
| 1.00 | 0.62 | **0.57** | 1.00 | 1.00 | 0.8500 |

Valeur retenue selon `(Proxy P@5, Proxy MRR)` sur validation : **`alpha = 0.85`**.

## 4. Résultats comparatifs sur le split Test (`test`, 20 requêtes)

| Méthode | Proxy P@5 | Proxy P@10 | Proxy Hit@5 | Proxy Hit@10 | Proxy MRR | Latence moy (ms) | Médiane (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BM25Okapi** | 0.560 | 0.515 | 0.85 | 0.95 | 0.7488 | 67.88 | 70.54 | 87.02 |
| **E5 + FAISS** | **0.800** | 0.685 | **1.00** | **1.00** | 0.9167 | 97.37 | 97.75 | 113.74 |
| **Hybride pondéré (α=0.85)** | 0.750 | 0.690 | **1.00** | **1.00** | **0.9250** | 111.05 | 112.09 | 135.31 |
| **Hybride RRF (α=0.85)** | 0.760 | **0.715** | **1.00** | **1.00** | 0.8833 | 112.31 | 107.65 | 141.38 |

> Note : la première requête à `alpha=0.0` dans le sweep de validation incluait le chargement initial à froid du modèle E5 (hors régime permanent). Toutes les mesures du split Test reflètent le régime permanent à chaud.

## 5. Analyse et limites

- **Multilingue FR/EN :** BM25 seul obtient `Proxy P@5 = 0.56` car une moitié des requêtes est en français alors que les CV du corpus sont majoritairement en anglais. `intfloat/multilingual-e5-base` comble efficacement cet écart (`Proxy Hit@5 = 1.00`).
- **Complémentarité hybride :** la fusion pondérée (`α=0.85`) obtient le meilleur **MRR (0.9250)** et la fusion **RRF** le meilleur **Proxy P@10 (0.715)**.
- **Limites :**
  1. Les métriques actuelles sont des **proxies de catégorie** et non des annotations humaines définitives de pertinence fine (`Recall@5` humain à compléter via `reports/search/annotations_template.csv`).
  2. Sur CPU, l'index local a été construit avec `chunk_mode=head` et `max_seq_length=256` (6 min vs ~77 min en multi-segments complet). Le mode `--chunk-mode full` est implémenté et prêt pour exécution sur GPU.

## 6. Comparaison chunking complet (`448/64`) vs mode `256 tokens`

Mesurée réellement avec `scripts/search/compare_chunking.py` (`reports/search/chunking_comparison.json`) :
- **Sur les 2 647 CV du corpus :**
  - `head_256` : **2 647** vecteurs (1 par CV, temps réel mesuré sur CPU : `368,24 s`).
  - `full_448_64` : **9 267** vecteurs (`2 460` CV multi-segments = **92,94 %** du corpus, moyenne **3,5 segments/CV**, max **21 segments** pour un seul CV, temps de segmentation : `43,0 s`).
- **Benchmark stratifié réel (48 CV longs répartis sur les 24 catégories, 350 segments complets, 17 requêtes de test) :**

| Mode | Vecteurs (échantillon) | Proxy P@5 | Proxy MRR | Temps encodage | Overlap Top-5 |
|---|---:|---:|---:|---:|---:|
| **`head_256`** | 48 | 0.2353 | 0.5265 | 60,79 s | — |
| **`full_448_64`** | 350 | **0.2471** (+5,0 %) | **0.5412** (+2,8 %) | 389,77 s (6,4× plus lent) | **69,41 %** |

*Conclusion :* le chunking complet améliore effectivement la pertinence sur les CV longs (30,6 % des résultats Top-5 changent), mais son coût CPU est ~6,4× plus élevé. `head_256` constitue donc le compromis pragmatique local sur CPU, et `full_448_64` est recommandé sur GPU.

## 7. Graphiques générés localement

Les graphiques agrégés sont disponibles dans `reports/search/` :
- `alpha_sweep_validation.png`
- `methods_comparison_test.png`
- `latency_comparison.png`
