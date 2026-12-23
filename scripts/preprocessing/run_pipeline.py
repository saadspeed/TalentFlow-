"""End-to-end preprocessing pipeline runner (Phases 1-6) for TalentFlow AI.

Usage from project root:
    python -m scripts.preprocessing.run_pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.preprocessing.clean_esco import run_clean_esco
from scripts.preprocessing.clean_jobs import run_clean_jobs
from scripts.preprocessing.clean_resumes import run_clean_resumes
from scripts.preprocessing.clean_synthetic import run_clean_synthetic
from scripts.preprocessing.inspect_data import get_project_root, run_inspection
from scripts.preprocessing.validate_data import run_all_validations


def generate_figures(
    root: Path,
    inspection: dict[str, Any],
    resumes_df: pd.DataFrame,
    resumes_summary: dict[str, Any],
    jobs_summary: dict[str, Any],
    esco_summary: dict[str, Any],
    synth_summary: dict[str, Any],
) -> list[str]:
    """Generate Phase 6 figures in reports/figures/."""
    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Records Before vs After Cleaning
    labels = ["Resume.csv", "UpdatedResumeDataSet", "Jobs", "ESCO Skills", "ESCO Occupations", "Synthetic"]
    before_counts = [
        inspection["resume_csv"]["rows"],
        inspection["updated_resumes"]["rows"],
        inspection["jobs"]["rows"],
        inspection["esco"]["skills"]["rows"],
        inspection["esco"]["occupations"]["rows"],
        inspection["synthetic"]["rows"],
    ]
    after_counts = [
        resumes_summary["sources"][0]["rows_after_clean"],
        resumes_summary["sources"][1]["rows_after_clean"],
        jobs_summary["final_rows"],
        esco_summary["skills"]["final_rows"],
        esco_summary["occupations"]["final_rows"],
        synth_summary["final_rows"],
    ]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - width / 2 for i in x], before_counts, width, label="Avant nettoyage", color="#94a3b8")
    ax.bar([i + width / 2 for i in x], after_counts, width, label="Après nettoyage", color="#2563eb")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Nombre d'enregistrements")
    ax.set_title("Nombre d'enregistrements avant vs après nettoyage par source")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    p1 = fig_dir / "records_before_after.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    # 2. Duplicates Removed by Source
    dup_labels = ["Resume.csv", "UpdatedResumeDataSet", "Cross-Resume", "Jobs", "ESCO Skills", "ESCO Occ."]
    dup_counts = [
        resumes_summary["sources"][0]["dropped_duplicates"],
        resumes_summary["sources"][1]["dropped_duplicates"],
        resumes_summary["cross_dataset_duplicates_removed"],
        jobs_summary["dropped_duplicates"],
        esco_summary["skills"]["duplicates_removed"],
        esco_summary["occupations"]["duplicates_removed"],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(dup_labels, dup_counts, color="#ef4444")
    ax.set_ylabel("Doublons supprimés")
    ax.set_title("Doublons détectés et supprimés par source")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, dup_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5, str(val), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    p2 = fig_dir / "duplicates_removed.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    # 3. Top 15 Resume Categories After Integration
    cat_counts = resumes_df["category"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    cat_counts.sort_values().plot(kind="barh", ax=ax, color="#0ea5e9")
    ax.set_xlabel("Nombre de CV")
    ax.set_title("Top 15 catégories de CV après nettoyage et intégration")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    p3 = fig_dir / "resume_categories_distribution.png"
    plt.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3))

    return generated


def write_quality_report(
    root: Path,
    inspection: dict[str, Any],
    resumes_summary: dict[str, Any],
    jobs_summary: dict[str, Any],
    esco_summary: dict[str, Any],
    synth_summary: dict[str, Any],
    validation: dict[str, Any],
) -> Path:
    """Write Phase 6 Data Quality Report to reports/data_quality_report.md."""
    report_path = root / "reports" / "data_quality_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    r1 = inspection["resume_csv"]
    r2 = inspection["updated_resumes"]
    j = inspection["jobs"]
    e = inspection["esco"]
    s = inspection["synthetic"]

    anon = resumes_summary["anonymization_masked_counts"]
    res_pii = resumes_summary["post_anonymization_residual"]

    val_lines = []
    for item in validation["results"]:
        status = "PASS" if item["passed"] else "FAIL"
        failed = [k for k, v in item["checks"].items() if not v]
        detail = "Tous les contrôles réussis" if not failed else f"Échecs: {', '.join(failed)}"
        val_lines.append(f"| {item['dataset']} | **{status}** | {detail} |")

    content = f"""# Rapport de Qualité des Données — TalentFlow AI (Phases 1 à 6)

## 1. Présentation des datasets
Ce rapport documente le pipeline complet de prétraitement des données (Phases 1 à 6) pour la plateforme **TalentFlow AI**.
Cinq sources brutes ont été analysées et traitées sans modification des fichiers originaux :
1. `data/raw/resumes/Resume.csv` (CV textuels et HTML catégorisés)
2. `data/raw/resumes/UpdatedResumeDataSet.txt` (CV textuels catégorisés)
3. `data/raw/job_descriptions/training_data.txt` (Offres d'emploi)
4. `data/raw/esco/Skills Taxonomy-ESCO/` (Référentiel européen ESCO : compétences, métiers, relations, groupes)
5. `data/raw/other/train-00000-of-00001.parquet` (Profils synthétiques pour expérimentation matching)

## 2. Dimensions initiales
| Source | Format | Lignes | Colonnes | Doublons exacts/texte |
|---|---|---:|---:|---:|
| `Resume.csv` | CSV (UTF-8) | {r1['rows']} | {r1['cols']} | {r1['text_duplicates']} (texte) |
| `UpdatedResumeDataSet.txt` | TXT/CSV (UTF-8) | {r2['rows']} | {r2['cols']} | {r2['exact_duplicates']} |
| `training_data.txt` | TXT/CSV (UTF-8) | {j['rows']} | {j['cols']} | {j['title_desc_duplicates']} |
| `skills_en.csv` (ESCO) | CSV (UTF-8) | {e['skills']['rows']} | {e['skills']['cols']} | {e['skills']['duplicate_conceptUri_rows']} lignes URI dupliquées |
| `occupations_en.csv` (ESCO) | CSV (UTF-8) | {e['occupations']['rows']} | {e['occupations']['cols']} | {e['occupations']['duplicate_conceptUri_rows']} lignes URI dupliquées |
| `occupationSkillRelations_en.csv` | CSV (UTF-8) | {e['occupation_skill_relations']['rows']} | {e['occupation_skill_relations']['cols']} | {e['occupation_skill_relations']['exact_duplicates']} |
| `train-00000-of-00001.parquet` | Parquet | {s['rows']} | {s['cols']} | {s['exact_duplicates']} |

## 3. Problèmes identifiés
- **`Resume.csv`** : 1 CV vide/inutilisable (même après fallback HTML `Resume_html`), 2 doublons textuels, présence d'informations personnelles (emails, téléphones, URLs), catégories en `UPPER-KEBAB-CASE`.
- **`UpdatedResumeDataSet.txt`** : **796 doublons exacts** sur 962 lignes (seulement 166 CV uniques), **728 lignes avec anomalies d'encodage (mojibake)** type `NaÃ¯ve Bayes`, présence d'emails et URLs, catégories en Title Case hétérogènes par rapport à `Resume.csv`.
- **`training_data.txt`** : 4 descriptions de test ou inutilisables (`< 50` caractères, ex. `"this is a test"`, `"testing the app"`), caractères de contrôle/espaces irréguliers.
- **ESCO** : 21 `conceptUri` dupliqués dans `skills_en.csv` (42 lignes) et 4 `conceptUri` dupliqués dans `occupations_en.csv` (8 lignes) ne différant que par `modifiedDate` ; `altLabels` multi-lignes à normaliser ; 59 valeurs manquantes sur `skillType` dans les relations.
- **Dataset synthétique** : colonnes `skills` et `experience_bullets` stockées sous forme de tableaux NumPy (`numpy.ndarray`), aucun label de pertinence présent.

## 4. Techniques sélectionnées et justifications
| Dataset | Problème observé | Technique choisie | Justification | Résultat avant/après |
|---|---|---|---|---|
| `Resume.csv` | 1 CV vide + `Resume_html` redondant + 2 doublons + PII | Extraction fallback BeautifulSoup, suppression `< 50` car., déduplication texte, masquage regex `[EMAIL]`/`[PHONE]`/`[URL]` | Préserve `C++`, `C#`, `.NET`, chiffres et casse ; évite la redondance HTML | {r1['rows']} → {resumes_summary['sources'][0]['rows_after_clean']} lignes |
| `UpdatedResumeDataSet.txt` | 728 lignes mojibake + 796 doublons + PII | Réparation `ftfy.fix_text()`, normalisation espaces, déduplication, masquage PII | Corrige l'encodage UTF-8/Latin-1 sans détruire les termes techniques | {r2['rows']} → {resumes_summary['sources'][1]['rows_after_clean']} lignes |
| Intégration CV | Catégories hétérogènes (`Advocate` vs `ADVOCATE`) | Standardisation `UPPER_SNAKE_CASE` + `candidate_id` stable | Unifie les schémas tout en conservant `source_dataset` et `source_id` | {resumes_summary['final_rows']} CV intégrés ({resumes_summary['final_categories']} catégories) |
| `training_data.txt` | 4 offres test/vides (`< 50` car.) | Filtrage longueur minimale + nettoyage espaces/`ftfy` | Élimine le bruit sans supprimer les compétences ni la ponctuation technique | {j['rows']} → {jobs_summary['final_rows']} offres |
| ESCO | `conceptUri` dupliqués par `modifiedDate`, `altLabels` multi-lignes | Tri `modifiedDate` + `keep='last'`, jointure groupes sans multiplication | Préserve URI officielles, synonymes et relations `essential`/`optional` | Skills : {e['skills']['rows']} → {esco_summary['skills']['final_rows']} ; Occ : {e['occupations']['rows']} → {esco_summary['occupations']['final_rows']} |
| Synthétique | Tableaux NumPy, espaces irréguliers | Nettoyage chaînes + déduplication par candidat des listes `skills`, séparation conservée | Préserve le schéma structuré sans fusion artificielle avec les CV textuels | {s['rows']} → {synth_summary['final_rows']} profils |

*Note méthodologique* : SMOTE, PCA, StandardScaler, MinMaxScaler, suppression des stopwords, stemming, lemmatisation, suppression globale de ponctuation/chiffres et mise en minuscules irréversible ont été **volontairement exclus** car inadaptés aux données textuelles NLP/LLM.

## 5. Transformations effectuées & 6. Dimensions après traitement
- `data/processed/resumes/resumes_clean.csv` : **{resumes_summary['final_rows']}** lignes × 5 colonnes (`candidate_id`, `source_id`, `source_dataset`, `resume_text`, `category`)
- `data/processed/job_descriptions/job_descriptions_clean.csv` : **{jobs_summary['final_rows']}** lignes × 5 colonnes (`job_id`, `job_title`, `job_description`, `company_name`, `description_length`)
- `data/processed/skills/esco_skills_clean.csv` : **{esco_summary['skills']['final_rows']}** lignes × 8 colonnes
- `data/processed/skills/esco_occupations_clean.csv` : **{esco_summary['occupations']['final_rows']}** lignes × 8 colonnes
- `data/processed/skills/esco_relations_clean.csv` : **{esco_summary['relations']['final_rows']}** lignes × 8 colonnes
- `data/processed/skills/skills_taxonomy.csv` : **{esco_summary['skills_taxonomy']['final_rows']}** lignes × 5 colonnes (`skill_id`, `preferred_label`, `alternative_labels`, `skill_group`, `source`)
- `data/processed/synthetic/synthetic_candidates_clean.parquet` : **{synth_summary['final_rows']}** lignes × 9 colonnes

## 7. Doublons supprimés
- `Resume.csv` : {resumes_summary['sources'][0]['dropped_duplicates']} doublons textuels
- `UpdatedResumeDataSet.txt` : {resumes_summary['sources'][1]['dropped_duplicates']} doublons textuels
- Inter-datasets CV : {resumes_summary['cross_dataset_duplicates_removed']} doublons
- Offres d'emploi : {jobs_summary['dropped_duplicates']} doublons
- ESCO Skills : {esco_summary['skills']['duplicates_removed']} doublons d'URI
- ESCO Occupations : {esco_summary['occupations']['duplicates_removed']} doublons d'URI

## 8. Valeurs manquantes restantes
- `resumes_clean.csv` : 0 valeur manquante sur les colonnes requises.
- `job_descriptions_clean.csv` : 0 valeur manquante sur les colonnes requises.
- ESCO : les champs descriptifs facultatifs (`description`, `alternative_labels`, `skill_group`, `skillType` sur 59 relations) sont conservés tels quels afin de ne pas supprimer d'entités valides.
- `synthetic_candidates_clean.parquet` : 0 valeur manquante sur les champs scalaires.

## 9. Résultats des validations (Phase 5)
| Dataset | Statut | Détails |
|---|---|---|
{chr(10).join(val_lines)}

## 10. Contrôles de confidentialité
- Éléments masqués automatiquement : {anon['emails_masked']} emails, {anon['phones_masked']} numéros de téléphone, {anon['urls_masked']} URLs, {anon['labeled_names_masked']} lignes `Name:`, {anon['labeled_addresses_masked']} lignes `Address:`.
- Contrôle post-anonymisation (motifs regex) : {res_pii['emails']} emails résiduels, {res_pii['urls']} URLs résiduelles, {res_pii['phones']} numéros résiduels.
- **Limitation importante** : {resumes_summary['anonymization_limitation']}

## 11. Problèmes non résolus
- L'anonymisation par expressions régulières ne garantit pas la suppression de noms propres ou d'adresses postales non structurées dans le texte libre des CV.
- Le dataset synthétique (`synthetic_candidates_clean.parquet`) ne contient pas d'offres d'emploi ni de labels de pertinence (matching score), ce qui devra être pris en compte lors de l'étape d'expérimentation IA.

## 12. Description des fichiers livrés & Visualisations
- Graphiques générés dans `reports/figures/` :
  - `records_before_after.png`
  - `duplicates_removed.png`
  - `resume_categories_distribution.png`

## 13. Recommandations pour les modules IA
- **CV Parsing** : utiliser `resumes_clean.csv` (`resume_text` conserve la casse, les symboles techniques et les sauts de ligne).
- **NLP / Embeddings** : appliquer la tokenisation adaptée au modèle cible (BERT/Sentence-Transformers/LLM) sans perdre `C++`, `C#`, `.NET`.
- **Matching** : croiser `resumes_clean.csv` et `job_descriptions_clean.csv` ; utiliser `synthetic_candidates_clean.parquet` pour les tests structurés.
- **Normalisation ESCO** : exploiter `skills_taxonomy.csv` (`preferred_label` + `alternative_labels`) et `esco_relations_clean.csv` (`essential` vs `optional`).
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def run_pipeline(root: Path | None = None) -> dict[str, Any]:
    """Execute Phases 1-6 end-to-end."""
    root = root or get_project_root()

    inspection = run_inspection(root)
    resumes_df, resumes_summary = run_clean_resumes(root)
    jobs_df, jobs_summary = run_clean_jobs(root)
    esco_tables, esco_summary = run_clean_esco(root)
    synth_df, synth_summary = run_clean_synthetic(root)
    validation = run_all_validations(root)
    figures = generate_figures(
        root, inspection, resumes_df, resumes_summary, jobs_summary, esco_summary, synth_summary
    )
    report_path = write_quality_report(
        root, inspection, resumes_summary, jobs_summary, esco_summary, synth_summary, validation
    )

    return {
        "inspection": inspection,
        "resumes_summary": resumes_summary,
        "jobs_summary": jobs_summary,
        "esco_summary": esco_summary,
        "synth_summary": synth_summary,
        "validation": validation,
        "figures": figures,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    result = run_pipeline()
    print(
        json.dumps(
            {
                "resumes_final": result["resumes_summary"]["final_rows"],
                "jobs_final": result["jobs_summary"]["final_rows"],
                "esco_skills_final": result["esco_summary"]["skills"]["final_rows"],
                "esco_occupations_final": result["esco_summary"]["occupations"]["final_rows"],
                "esco_relations_final": result["esco_summary"]["relations"]["final_rows"],
                "synthetic_final": result["synth_summary"]["final_rows"],
                "validation_all_passed": result["validation"]["all_passed"],
                "report_path": result["report_path"],
                "figures": result["figures"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
