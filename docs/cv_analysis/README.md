# Module 3 : analyse des CV

Le module lit le texte anonymisé d'un CV et en tire des faits vérifiables : compétences,
liens ESCO, durée d'expérience, diplômes. Il fonctionne par règles. Aucun modèle n'est
entraîné et aucun texte ne quitte la machine.

## Brancher la route

Le routeur est prêt mais n'est pas encore enregistré. Il manque deux lignes dans `backend/main.py` :

```python
from backend.routers.cv_analysis import router as cv_analysis_router
app.include_router(cv_analysis_router)
```

`GET /api/candidates/{candidate_id}/analysis` renvoie les cinq champs de
`frontend/API_CONTRACTS.md`, section 2 :

```json
{
  "candidate_id": "cand_demo",
  "skills": ["Python", "SQL", "Kubernetes"],
  "esco_normalized_skills": ["Python (computer programming)", "SQL"],
  "experience_years": 2.5,
  "education": ["Master informatique (en cours)"]
}
```

| Code | Sens |
|---|---|
| 200 | Analyse faite. Des listes vides et `null` sont un résultat valide. |
| 404 | Candidat inconnu. |
| 422 | Identifiant mal formé, refusé avant toute requête SQL. |
| 503 | Base indisponible ou table `skills` vide. Message volontairement général. |

`experience_years` vaut `null` si la durée est inconnue. `0` est une vraie valeur, à ne pas confondre.

## Utiliser les faits en Python (C2, C4, C5)

```python
from datetime import date
from src.cv_analysis.domain import Status
from src.cv_analysis.lexicon import Lexicon, load_extra_terms
from src.cv_analysis.service import analyze_candidate

lexicon = Lexicon.from_rows(rows, load_extra_terms())  # une seule fois : plusieurs secondes
profile = analyze_candidate(candidate, lexicon, today=date.today())

attestees = profile.skills_with(Status.ACCEPTED)
niees = profile.skills_with(Status.NEGATED)
```

`candidate` est une ligne de la table `candidates` ou de `resumes_clean.csv` : il faut
`candidate_id`, `source_dataset` et `resume_text`. `rows` vient de la table `skills` ou de
`esco_skills_clean.csv` : il faut `skill_id`, `preferred_label` et `alternative_labels`.

| Attribut | Contenu |
|---|---|
| `facts` | Toutes les mentions : `label`, `span`, `name`, `skill_id`, `method`, `status`. |
| `status` | `accepted`, `negated`, `planned` ou `uncertain`. |
| `skill_id` | Identifiant ESCO, ou `None` si la compétence est absente d'ESCO ou ambiguë. |
| `periods` | Périodes datées et leur nature : travail, stage, études, inconnue. |
| `experience_months`, `experience_status` | Total et raison d'une absence : `computed`, `uncertain`, `unknown`. |
| `education` | Diplômes, `stated` ou `in_progress`. |
| `positions` | Métiers ESCO proches d'une période datée, si le lexique des métiers est fourni. |
| `version`, `lexicon_version` | Recalculer les analyses stockées dès que l'une des deux change. |

Un `CvProfile` contient des extraits du CV. Il ne doit sortir ni par l'API, ni dans les
journaux, ni vers MLflow. `tests/cv_analysis/test_consumers.py` montre un usage par module.

## Le fichier de profils pour la recherche (C2) et le matching (C4)

```bash
python -m src.cv_analysis.export
```

La commande lit `data/processed/` et écrit `data/processed/resumes/candidates_enriched.json`, le
chemin attendu par `src/search/config.py`. Durée : environ 40 s pour 2 647 CV.

| Clé | Contenu |
|---|---|
| `candidate_id` | Clé de jointure. |
| `skills` | Compétences attestées. Une compétence niée ou prévue n'y figure jamais. |
| `years_experience` | Même valeur que `experience_years` dans l'API. `null` si inconnue, jamais `0` par défaut. |
| `education`, `job_titles` | Diplômes et métiers trouvés près d'une date. |
| `esco_skill_ids` | Identifiants ESCO sûrs, comparables à `skills.skill_id` et `occupation_skills`. |
| `analysis_version` | Règles et vocabulaire utilisés. S'il change, il faut réindexer. |

L'API et ce fichier donnent les mêmes valeurs : vérifié sur les 2 647 candidats.

**Attention avec DVC.** Ce fichier est dans `data/processed/`, une sortie de DVC. `dvc status`
signalera donc ce dossier comme modifié : c'est normal. `dvc repro` le supprime : relancez la
commande. Ne faites pas `dvc commit` pour l'enregistrer.

## Fonctionnement

```mermaid
flowchart LR
  T["resume_text"] --> S["sections.py<br/>rubriques"]
  T --> L["lexicon.py<br/>mentions et ESCO"]
  L --> K["skills.py<br/>faux amis"]
  K --> C["context.py<br/>négation, projet"]
  S --> X["experience.py<br/>périodes"]
  S --> E["education.py<br/>diplômes"]
  C --> P["service.py<br/>CvProfile"]
  X --> P
  E --> P
  P --> V["public_analysis<br/>5 champs"]
  V --> R["routers/cv_analysis.py"]
```

| Règle | Convention |
|---|---|
| Positions | Caractères Python, début inclus, fin exclue : `resume_text[a:b] == label`. |
| Recherche | L'expression la plus longue gagne : « SQL Server » avant « SQL ». |
| Alias ambigu | La compétence est gardée sans identifiant. Rien n'est choisi au hasard. |
| Noms de produits (Excel, Oracle) | Bonne casse au milieu d'une phrase, sinon `uncertain`. |
| Mots courants (Go, R, Spring) | Bonne casse et contexte technique : « class of Spring 2014 » n'est pas un outil. |
| Mots généraux, notés `~` (« scheduling ») | Comptés seulement dans une rubrique Compétences. |
| Domaine d'un diplôme | « Bachelor : Computer Science » relève de la formation, pas des compétences. |
| Contradiction | Une mention niée et une mention attestée sont conservées ; la compétence reste publique. |
| Durée | Du mois de début inclus au mois de fin exclu. Les chevauchements comptent une fois. |
| Année seule | Elle vaut janvier : « 2019 - 2021 » donne 24 mois. |
| Dates incohérentes ou futures | Total `null`, jamais une estimation. |
| Stages | Repérés, mais exclus du total. Règle à confirmer par l'équipe. |

**« Présent » dans un CV importé.** Les deux jeux (`Resume.csv`, `UpdatedResumeDataSet.txt`) datent
des années 2010. Lire « jusqu'à présent » à la date d'aujourd'hui ajoute une dizaine d'années.
« Présent » y vaut donc juillet 2015, ou la date la plus récente citée dans une période du
CV si elle est postérieure. Pour toute autre source, « présent » est la date du jour. Le réglage est
`ARCHIVE_DATE`, dans `service.py`.

Les compétences absentes d'ESCO, comme Docker, viennent de `src/cv_analysis/extra_terms.txt`.
Une ligne suffit pour en ajouter une ; aucun identifiant ne s'y écrit.

## Tests et mesures

```bash
python -m pytest tests/cv_analysis
```

Les tests n'utilisent ni la base ni un vrai CV. Trois mesures existent. Elles ne répondent pas à la
même question.

**1. Sur les 2 647 vrais CV : le module fonctionne-t-il ?**

| Contrôle | Résultat |
|---|---|
| Erreurs | 0 |
| Preuves inexactes (`resume_text[a:b] != label`) | 0 |
| Réponses 200 de l'API, PostgreSQL jetable | 2 647 sur 2 647 |
| Temps de réponse, un appel à la fois | 30 ms (médiane), 50 ms (p95) |
| Compétences par CV | 19 (médiane, `Resume.csv`), 13 (`UpdatedResumeDataSet.txt`) |
| Durée connue | 2 422 CV. Seulement 7 sur 166 dans `UpdatedResumeDataSet.txt`, qui date peu ses emplois. |

**2. Avec des réponses écrites par les candidats : est-ce plausible ?**

- Certains CV déclarent leurs compétences sous la forme « Java - Exprience - 24 months ». Le
  module en retrouvait 68,2 % avant l'ajout de vocabulaire (566 compétences, 110 CV). Après l'ajout,
  il en retrouve **79,3 %** sur la moitié de contrôle (276 compétences, 58 CV). ESCO seul : 39,9 %.
  Ce chiffre reste un peu optimiste : 20 termes manqués avaient été repérés sur les deux moitiés.
- 455 CV déclarent « N years of experience ». L'écart médian entre cette déclaration et la durée
  calculée est de 0,0 an ; 60 % des CV sont à 3 ans près ou moins. Les candidats arrondissent, et
  `ARCHIVE_DATE` a été choisie avec une moitié de ces CV puis vérifiée sur l'autre.

Le premier point mesure le rappel, pas la précision, et surtout sur des profils informatiques.

**3. Sur 12 CV fictifs (57 compétences), une seule mesure, règles gelées, lexique `f0b614df8b4c`**

| Variante | Précision | Rappel | F1 |
|---|---|---|---|
| Libellés ESCO | 88,9 % | 28,1 % | 42,7 % |
| + alias ESCO | 86,4 % | 33,3 % | 48,1 % |
| + vocabulaire complémentaire | 86,9 % | 93,0 % | 89,8 % |
| + règles de contexte (retenue) | 96,3 % | 91,2 % | **93,7 %** |

Ce score est optimiste : une même personne a écrit les règles et le corrigé. `blind.jsonl` sert
depuis de test de non-régression. Les négations y sont aussi bien plus fréquentes que dans les vrais CV.

**La précision et le F1 sur de vrais CV, jugés par un humain, sont non mesurés.** L'outil est prêt :

```bash
python -m src.cv_analysis.annotation page lots.json --lot test   # page locale à remplir, sans réseau
python -m src.cv_analysis.annotation score lots.json annotations_test.json --second autre_personne.json
```

`lots.json` contient `{"reglage": [...], "test": [...]}`, des listes de `candidate_id`. La page et les
annotations contiennent des CV : elles restent hors de Git. Le lot de test sert une seule fois.

## Limites connues

- ESCO n'est chargé qu'en anglais. Le français dépend du vocabulaire complémentaire.
- Pas de lemmatisation : une compétence reformulée (« managed several projects ») est manquée.
- Une compétence simplement citée peut être comptée : le module ne juge pas le niveau.
- Le module rapporte ce que le CV affirme. Il ne vérifie pas que c'est vrai.
- Le premier appel construit le lexique : 4 à 10 s selon la charge. C1 peut appeler `get_lexicon()` au démarrage.
- `PHONE_RE` (`scripts/preprocessing/clean_resumes.py`) masque aussi des dates : 77 masques contiennent une
  année plausible, dans 42 CV sur 2 484. La durée de ces CV peut être fausse ou inconnue.
