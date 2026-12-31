# Module 3 : analyse des CV

Le module lit le texte anonymisé d'un CV et en tire des faits vérifiables : compétences,
liens ESCO, durée d'expérience, diplômes. Il fonctionne par règles. Aucun modèle n'est
entraîné et aucun texte ne quitte la machine.

## Brancher la route

Le routeur est prêt mais n'est pas encore enregistré. Saad (C1) ajoutera ces deux lignes dans `backend/main.py` :

```python
from backend.routers.cv_analysis import router as cv_analysis_router
app.include_router(cv_analysis_router)
```

`GET /api/candidates/{candidate_id}/analysis` renvoie les cinq champs de `frontend/API_CONTRACTS.md`, puis
trois ajouts : `experience_is_estimated`, `experience_reference_date` et `internships`.

**[`CONTRAT_JSON.md`](CONTRAT_JSON.md) décrit chaque champ**, pour l'API et pour le fichier lu par la recherche
et le matching, avec un exemple réel et les hypothèses sur les dates et les stages.

La fiche React est proposée dans [`integration/C1-fiche-candidat.patch`](integration/C1-fiche-candidat.patch).
Le patch modifie `Candidates.jsx`, `api.js` et `API_CONTRACTS.md`. À appliquer depuis la racine du dépôt :

```bash
git apply --check docs/cv_analysis/integration/C1-fiche-candidat.patch
git apply docs/cv_analysis/integration/C1-fiche-candidat.patch
```

| Code | Sens |
|---|---|
| 200 | Analyse faite. Des listes vides et `null` sont un résultat valide. |
| 404 | Candidat inconnu. |
| 422 | Identifiant mal formé, refusé avant toute requête SQL. |
| 503 | Base indisponible ou table `skills` vide. Message volontairement général. |

`experience_years` vaut `null` si la durée est inconnue. `0` est une vraie valeur, à ne pas confondre.

## Analyser un texte

```python
from src.cv_analysis.service import analyze_cv

profile = analyze_cv(resume_text)
```

Le texte suffit. ESCO est lu dans `data/processed/skills/`, une seule fois : le premier appel prend
quelques secondes. « Présent » est lu à la date du jour ; pour un CV plus ancien, donner
`reference=date(2015, 7, 1)`.

**Exemple réel** : [`exemple/cv.txt`](exemple/cv.txt) est un CV du jeu public `Resume.csv`
([Kaggle, CC0](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)), tel qu'il est dans
`resumes_clean.csv`. [`exemple/profil.json`](exemple/profil.json) est la sortie du module. Un test vérifie que
les deux fichiers restent d'accord.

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
chemin attendu par `src/search/config.py`. Durée : environ 50 s pour 2 647 CV.

Les clés, leurs types et les valeurs vides sont dans [`CONTRAT_JSON.md`](CONTRAT_JSON.md), partie 1.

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
  P --> V["public_analysis<br/>8 champs"]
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
| Métiers | Le métier ESCO le plus proche d'une période de travail, dans la même phrase. |
| Stages | Listés à part dans `internships`, exclus du total. |

**« Présent » dans un CV importé.** Les deux jeux (`Resume.csv`, `UpdatedResumeDataSet.txt`) datent
des années 2010. Lire « jusqu'à présent » à la date d'aujourd'hui ajoute une dizaine d'années.
« Présent » y vaut donc juillet 2015, ou la date la plus récente citée dans une période du
CV si elle est postérieure. La durée est alors signalée par `experience_is_estimated`. Pour toute autre source, « présent » est la date du jour. Le réglage est
`ARCHIVE_DATE`, dans `service.py`.

Les compétences absentes d'ESCO, comme Docker, viennent de `src/cv_analysis/extra_terms.txt`.
Une ligne suffit pour en ajouter une ; aucun identifiant ne s'y écrit.

## Tests et mesures

```bash
python -m pytest tests/cv_analysis
```

Les tests n'utilisent pas la base. Un seul lit un vrai CV, celui de l'exemple ; il est ignoré si les
données ESCO sont absentes. Quatre mesures existent. Elles ne répondent pas à la
même question. Celle qui juge la qualité est la première.

**1. Sur 40 vrais CV annotés : précision, rappel et F1**

| Ce qui est mesuré | Précision | Rappel | F1 |
|---|---|---|---|
| Compétences, 605 attendues | **77,8 %** [71 – 84] | **42,8 %** [35 – 50] | **55,2 %** [47 – 62] |
| Compétences, mêmes bornes exactes | 65,0 % [58 – 71] | 33,7 % [27 – 40] | 44,4 % [38 – 50] |
| Diplômes, 77 attendus | 98,3 % [95 – 100] | 74,0 % [60 – 88] | 84,5 % [74 – 92] |

Entre crochets : intervalle à 95 %. Durée : 28 CV comparés, écart médian de 0,0 an, 96 % à un an près ou moins, une
durée non trouvée. Sur les 7 CV où elle est impossible à dire, le module n'invente rien. 4 CV ambigus sont exclus.

- **Qui a annoté : une IA (Claude), pas un humain.** Elle a aussi écrit les règles. Elle n'a pas vu la réponse du
  module avant de noter, mais ses choix peuvent favoriser le module. Un humain doit relire ces annotations.
- **Méthode.** 40 CV tirés au hasard une seule fois et réservés à cette mesure. Un passage de 1 500 caractères par CV
  pour les compétences ; le CV entier pour les diplômes et la durée. Une seule notation, règles figées (`c3-rules-3+f7303d1580a2`). Les versions 4 et 5 donnent exactement les mêmes réponses sur ces 40 CV. Le
  vocabulaire vient en partie des mots fréquents du corpus entier : le score peut en profiter un peu.
- **Lecture.** Une compétence affichée est juste environ 8 fois sur 10. Mais le module en manque plus de la
  moitié. Une compétence absente du profil peut donc être dans le CV : le matching doit dire « à vérifier ».
- **La durée** a été annotée avec la même date que le module pour « présent ». Cette mesure juge la lecture des
  dates, pas le choix de juillet 2015.

**2. Sur les 2 647 vrais CV : le module fonctionne-t-il ?**

| Contrôle | Résultat |
|---|---|
| Erreurs | 0 |
| Preuves inexactes (`resume_text[a:b] != label`) | 0 |
| Réponses 200 de l'API, PostgreSQL jetable | 2 647 sur 2 647 |
| Temps de réponse, un appel à la fois | 30 ms (médiane), 50 ms (p95) |
| Compétences par CV | 19 (médiane, `Resume.csv`), 13 (`UpdatedResumeDataSet.txt`) |
| Durée connue | 2 422 CV. Seulement 7 sur 166 dans `UpdatedResumeDataSet.txt`, qui date peu ses emplois. |

**3. Avec des réponses écrites par les candidats : est-ce plausible ?**

- Certains CV déclarent leurs compétences sous la forme « Java - Exprience - 24 months ». Le
  module en retrouvait 68,2 % avant l'ajout de vocabulaire (566 compétences, 110 CV). Après l'ajout,
  il en retrouve **79,3 %** sur la moitié de contrôle (276 compétences, 58 CV). ESCO seul : 39,9 %.
  Ce chiffre reste un peu optimiste : 20 termes manqués avaient été repérés sur les deux moitiés.
- 455 CV déclarent « N years of experience ». L'écart médian entre cette déclaration et la durée
  calculée est de 0,0 an ; 60 % des CV sont à 3 ans près ou moins. Les candidats arrondissent, et
  `ARCHIVE_DATE` a été choisie avec une moitié de ces CV puis vérifiée sur l'autre.

La première mesure de cette partie donne le rappel, pas la précision, et surtout sur des profils informatiques.

**4. Sur 12 CV fictifs (57 compétences), une seule mesure, règles gelées, lexique `f0b614df8b4c`**

| Variante | Précision | Rappel | F1 |
|---|---|---|---|
| Libellés ESCO | 88,9 % | 28,1 % | 42,7 % |
| + alias ESCO | 86,4 % | 33,3 % | 48,1 % |
| + vocabulaire complémentaire | 86,9 % | 93,0 % | 89,8 % |
| + règles de contexte (retenue) | 96,3 % | 91,2 % | **93,7 %** |

Ce score est optimiste : la même IA (Claude) a écrit les règles, les CV et le corrigé. `blind.jsonl` sert
depuis de test de non-régression. Les négations y sont aussi bien plus fréquentes que dans les vrais CV.

**Refaire la mesure avec un humain.** L'accord entre deux annotateurs donne aussi le score maximal réaliste :

```bash
python -m src.cv_analysis.annotation page lots.json --lot test   # page locale à remplir, sans réseau
python -m src.cv_analysis.annotation score lots.json annotations_test.json --second autre_personne.json
```

`lots.json` contient `{"reglage": [...], "test": [...]}`, des listes de `candidate_id`. La page et les
annotations contiennent des CV : elles restent hors de Git. Après un changement de règles fait pour améliorer ce score, il
faut tirer un nouveau lot de test.

## Limites connues

- ESCO n'est chargé qu'en anglais. Le français dépend du vocabulaire complémentaire.
- Pas de lemmatisation : une compétence reformulée (« managed several projects ») est manquée.
- La qualité des métiers n'est pas mesurée. ESCO n'a pas tous les intitulés : « Systems Manager » est manqué.
- Une compétence simplement citée peut être comptée : le module ne juge pas le niveau.
- Les négations sont très rares dans ces CV : leur effet sur le résultat est faible.
- Le module rapporte ce que le CV affirme. Il ne vérifie pas que c'est vrai.
- Le premier appel construit le lexique : 4 à 10 s selon la charge. C1 peut appeler `get_lexicon()` au démarrage.
- `PHONE_RE` (`scripts/preprocessing/clean_resumes.py`) masque aussi des dates : 77 masques contiennent une
  année plausible, dans 42 CV sur 2 484. La durée de ces CV peut être fausse ou inconnue.
