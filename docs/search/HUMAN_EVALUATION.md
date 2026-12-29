# Guide d'annotation humaine & interface locale — Module 2 (TalentFlow AI)

## 1. Pooling équitable et en aveugle (150 paires)

L'ancien gabarit `annotations_template.csv` provenait uniquement de BM25 (biais de sélection). Il a été remplacé par un **pool équilibré et en aveugle** (`reports/search/annotations_human.csv`) généré par :

```powershell
python -m scripts.search.build_annotation_pool --candidates-per-query 5 --alpha 0.85 --seed 42
```

Garanties méthodologiques :
- **Équité inter-moteurs** : sélection par tourniquet (`round-robin`) entre **BM25Okapi**, **E5 + FAISS** et **Hybride (α=0.85)**, avec rotation du moteur de départ à chaque requête.
- **Annotation en aveugle** : les 5 candidats de chaque requête sont mélangés de façon déterministe ; l'interface n'affiche **ni** le moteur source **ni** le rang d'origine.
- **Intégrité** : aucune annotation n'est pré-remplie (`relevance` strictement vide, `annotation_source = pending_human_annotation`).

## 2. Lancer l'interface locale d'annotation

```powershell
cd C:\Users\bilal\TalentFlow-
.venv\Scripts\Activate.ps1
$env:HF_HUB_OFFLINE = "1"
python -m scripts.search.annotate_app
```

Puis ouvrez dans votre navigateur : **http://127.0.0.1:8050**

### Fonctionnalités
- Affichage de la **requête**, du **métier (catégorie)**, des **compétences détectées** (correspondances surlignées en vert) et des **extraits pertinents du CV** (anonymisés).
- **Grille de notation** :
  - **`0` — Non pertinent** : métier ou compétences incompatibles.
  - **`1` — Partiellement pertinent** : domaine proche ou partie des compétences attendues.
  - **`2` — Très pertinent** : forte adéquation métier + compétences clés.
- **Sauvegarde automatique** immédiate dans `reports/search/annotations_human.csv` à chaque clic (reprise automatique à la première paire non annotée).
- **Raccourcis clavier** : `0`, `1`, `2` pour noter · `←` / `→` pour naviguer · `N` pour la prochaine paire non annotée.
- **Bouton « Calculer les métriques & graphiques »** directement dans l'interface.

## 3. Calcul manuel en ligne de commande (après annotation)

```powershell
python -m scripts.search.score_human_annotations --annotations reports/search/annotations_human.csv --alpha 0.85
```

Fichiers générés automatiquement dans `reports/search/` :
- `human_evaluation_summary.json`
- `human_evaluation_report.md`
- `human_methods_comparison.png`
- `human_latency_comparison.png`

## 4. Limite importante sur le calcul de `Recall@5`

Le pool contient **5 candidats annotés par requête** (`150` paires sur `30 × 2 647 = 79 410` paires possibles).
Par conséquent :
- Le **`Recall@5`** calculé est un **Recall@5 relatif au pool annoté** (*pooled Recall@5*) et **non** un Recall@5 exhaustif sur l'ensemble des 2 647 CV.
- Les candidats présents dans le Top-5 d'un moteur mais absents du pool de 5 candidats sont traités de manière conservative comme non annotés / non pertinents dans `Precision@5`.
- Cette limite est explicitement rappelée dans l'interface web, le JSON et le rapport Markdown générés.
