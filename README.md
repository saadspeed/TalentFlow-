# TalentFlow AI

Plateforme intelligente de recrutement basée sur l'IA.

## Technologies
- Python
- FastAPI
- React
- Machine Learning / NLP
- DVC
- MLflow
- MinIO

## Data Preprocessing (Phases 1 à 6)

### Installation des dépendances
```bash
pip install -r requirements.txt
```

### Exécution du pipeline complet (sans Jupyter)
Depuis la racine du projet :
```bash
python -m scripts.preprocessing.run_pipeline
```

### Exécution des tests automatisés
```bash
pytest tests/test_preprocessing.py -v
```

### Notebook principal
- `notebooks/01_complete_data_preprocessing.ipynb` : exploration, visualisations et démonstration des 6 phases s'appuyant sur les modules de `scripts/preprocessing/`.

### Rapports et sorties
- Données traitées : `data/processed/` (`resumes/`, `job_descriptions/`, `skills/`, `synthetic/`)
- Rapport de qualité : `reports/data_quality_report.md`
- Graphiques : `reports/figures/`
