# Contrat JSON du module 3

| Vous êtes | Vous lisez |
|---|---|
| Bilal (recherche) et Reda (matching) | Le fichier `candidates_enriched.json`, partie 1 |
| Saad (interface) | La réponse de `GET /api/candidates/{candidate_id}/analysis`, partie 2 |
| Tout le monde | Les règles communes et les hypothèses, parties 3 et 4 |

Version décrite : `c3-rules-4`.

## 1. Le fichier `candidates_enriched.json`

```bash
python -m src.cv_analysis.export
```

La commande écrit `data/processed/resumes/candidates_enriched.json` : une liste de 2 647 objets, un par
candidat, en 50 s environ. Le fichier n'est pas dans Git et `dvc repro` l'efface : relancez la commande.

Exemple réel, `cand_02361` (jeu public `Resume.csv`, CC0) :

```json
{
  "candidate_id": "cand_02361",
  "skills": ["AWS", "SSL", "control systems", "Customer service"],
  "years_experience": 4.3,
  "experience_is_estimated": true,
  "experience_reference_date": "2017-04",
  "internships": [{"start": "2010-06", "end": "2010-08", "months": 2}],
  "education": [
    "Bachelor of Science: Recording Arts Full Sail",
    "Associates of Science and Arts: Music Northwestern Michigan (en cours)"
  ],
  "job_titles": ["Audio/Visual Technician", "Tow Truck Driver", "Promoter", "stage hand"],
  "esco_skill_ids": [
    "d32db06e-bd06-4415-a7ab-1b0ee68caa9a",
    "4ff549c3-daa5-4def-9916-301c7bdf13b8",
    "15a33d76-4640-438d-ae64-fdc0c1d3eebc"
  ],
  "skill_details": [
    {"name": "AWS", "skill_id": null, "esco_label": null},
    {"name": "SSL", "skill_id": "d32db06e-bd06-4415-a7ab-1b0ee68caa9a", "esco_label": "ICT encryption"},
    {"name": "control systems", "skill_id": "4ff549c3-daa5-4def-9916-301c7bdf13b8", "esco_label": "control systems"},
    {"name": "Customer service", "skill_id": "15a33d76-4640-438d-ae64-fdc0c1d3eebc", "esco_label": "customer service"}
  ],
  "analysis_version": "c3-rules-4+f7303d1580a2"
}
```

| Clé | Type | Vide ou inconnu | Sens |
|---|---|---|---|
| `candidate_id` | texte | jamais | Clé de `candidates` et de `resumes_clean.csv`. |
| `skills` | liste de textes | `[]` | Compétences attestées par le CV. Une compétence niée ou seulement prévue n'y est jamais. |
| `years_experience` | nombre, une décimale | `null` | Années de travail, stages exclus. Même valeur que `experience_years` dans l'API. |
| `experience_is_estimated` | booléen | `false` | `true` si la durée dépend d'une date supposée pour « présent ». |
| `experience_reference_date` | `AAAA-MM` | `null` | Cette date supposée. |
| `internships` | liste d'objets | `[]` | Stages, à part. Voir la partie 4. |
| `education` | liste de textes | `[]` | Diplômes. « (en cours) » à la fin si le CV le dit. |
| `job_titles` | liste de textes | `[]` | Métiers trouvés à côté d'une date. |
| `esco_skill_ids` | liste d'identifiants | `[]` | Les `skill_id` non nuls, sans doublon. |
| `skill_details` | liste d'objets | `[]` | Un objet par compétence de `skills`, dans le même ordre. |
| `analysis_version` | texte | jamais | Règles + vocabulaire. Si elle change, il faut réindexer. |

### `skill_details` : relier une compétence à ESCO

| Clé | Sens |
|---|---|
| `name` | La compétence telle qu'elle est dans `skills`. |
| `skill_id` | L'identifiant ESCO, ou `null`. C'est la clé `skills.skill_id` et `occupation_skills.skill_id` de la base. |
| `esco_label` | Le libellé officiel ESCO, ou `null`. Les deux sont `null` ensemble. |

Contrôle sur les 2 647 profils : 52 374 compétences, dont 38 149 reliées à 1 611 identifiants différents. Tous
existent dans `esco_skills_clean.csv`, avec le même libellé, et 1 518 sont liés à au moins un métier dans
`esco_relations_clean.csv`, la source de `occupation_skills`.

**`skill_id: null` ne veut pas dire « compétence absente ».** ESCO ne connaît pas Docker ou AWS. Parfois, un
mot désigne plusieurs concepts : rien n'est alors choisi au hasard. Il faut donc deux comparaisons :

```python
def possede(profil, nom, skill_id=None):
    """Vrai si le candidat a la compétence, par identifiant ESCO ou par nom."""
    if skill_id and skill_id in profil["esco_skill_ids"]:
        return True
    return nom.casefold() in (s.casefold() for s in profil["skills"])
```

- **Bilal** : filtrer sur des mots entiers. Avec `"r" in "docker"`, un candidat qui connaît R passe le filtre Docker.
- **Reda** : deux compétences différentes peuvent avoir le même `skill_id`. Compter les identifiants de
  `esco_skill_ids`, déjà sans doublon, évite de compter deux fois le même concept.

## 2. La réponse de l'API

`GET /api/candidates/cand_02361/analysis` renvoie :

```json
{
  "candidate_id": "cand_02361",
  "skills": ["AWS", "SSL", "control systems", "Customer service"],
  "esco_normalized_skills": ["ICT encryption", "control systems", "customer service"],
  "experience_years": 4.3,
  "education": [
    "Bachelor of Science: Recording Arts Full Sail",
    "Associates of Science and Arts: Music Northwestern Michigan (en cours)"
  ],
  "experience_is_estimated": true,
  "experience_reference_date": "2017-04",
  "internships": [{"start": "2010-06", "end": "2010-08", "months": 2}]
}
```

Les cinq premiers champs sont ceux de `frontend/API_CONTRACTS.md`, inchangés. Les trois derniers sont des
ajouts : ils rendent visibles l'estimation et les stages. Une interface qui les ignore continue de marcher.

| Code | Sens |
|---|---|
| 200 | Analyse faite. Des listes vides et `null` sont un résultat valide. |
| 404 | Candidat inconnu. |
| 422 | Identifiant mal formé. |
| 503 | Base indisponible ou table `skills` vide. |

## 3. Règles métier validées par Saad (C1)

| Situation | Valeur | À ne pas faire |
|---|---|---|
| Expérience inconnue | `null` | Mettre `0` : le candidat passerait pour un débutant. |
| Aucun diplôme trouvé | `[]` | Mettre `null` ou un texte. |
| « Présent » lu à une date historique | `experience_is_estimated: true` | Afficher la durée sans prévenir. |
| Stages | Identifiables à part, dans `internships` | Les mélanger aux emplois sans le dire. |

Les stages ne sont pas comptés dans la durée de travail : c'est le choix du module 3. Pour changer cette règle, il
suffit de modifier `total_experience`, dans `src/cv_analysis/experience.py`.

Sur les 2 647 profils : 225 durées inconnues, 272 sans diplôme trouvé, 1 518 durées estimées, 242 CV avec au
moins un stage.

## 4. Hypothèses

### Dates d'expérience

| Cas dans le CV | Lecture | Exemple |
|---|---|---|
| « Présent », « Current » dans les deux jeux importés | Juillet 2015, ou la date la plus récente d'une période du CV si elle est postérieure | « 01/2014 to Current » → 18 mois |
| « Présent » dans une autre source | La date du jour ; la durée n'est pas marquée comme estimée | |
| Mois de début et de fin | Début inclus, fin exclue | « 01/2020 - 01/2021 » → 12 mois |
| Année seule | Elle vaut janvier | « 2019 - 2021 » → 24 mois |
| Emplois simultanés | Les mois communs comptent une fois | 2010-2012 et 2011-2013 → 3 ans |
| Trou entre deux emplois | Non compté | |
| Dates inversées ou futures pour un emploi | Total `null` | |
| Emploi sans aucune date | Ignoré ; `null` si aucun emploi n'est daté | |
| Études | Jamais comptées | |

**Pourquoi juillet 2015 ?** Les CV datent d'environ 2011 à 2021. Lire « présent » en 2026 ajoutait 11 ans à la
durée (médiane). La date a été choisie sur une moitié des CV qui déclarent leur nombre d'années, puis vérifiée
sur l'autre : l'écart médian y est de 0,0 an. Pour un CV donné, l'erreur peut atteindre quelques années : c'est
pour cela que la durée est signalée. Réglage : `ARCHIVE_DATE`, dans `src/cv_analysis/service.py`.

### Stages

Une période est un stage si elle est dans une rubrique « Internship » ou « Stage », ou si sa phrase contient
*intern*, *internship*, *apprentice*, *stagiaire*, *stage*, *alternance* ou *apprentissage*. En anglais, *stage*
veut dire « scène » : « stage costumes » ou « stage manager » restent des emplois.

| Clé de `internships` | Sens |
|---|---|
| `start` | `AAAA-MM`, ou `AAAA` si le CV ne donne que l'année. |
| `end` | Même format. `null` si le stage est en cours. |
| `months` | Durée en mois. `null` si elle est inconnue ou si le stage est en cours. Aucune estimation ici. |

- Un stage n'est jamais compté dans `years_experience`. Pour le compter, il suffit d'ajouter `months`, en
  faisant attention aux chevauchements avec un emploi.
- Un stage sans date n'est pas listé.
- Limite connue : 28 des 376 stages durent plus de 24 mois. Ce sont sans doute des emplois dont la phrase cite
  des stagiaires. Au-delà de 24 mois, mieux vaut vérifier dans le CV.
