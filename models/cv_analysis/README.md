# Modèles du module 3

**Aucun modèle à télécharger, et aucun modèle entraîné.** Le module fonctionne avec des règles et un lexique :

| Ressource | Où elle se trouve |
|---|---|
| Moteur de recherche | spaCy (`spacy.blank("en")` et `PhraseMatcher`), installé par `requirements.txt`, sans modèle de langue |
| 13 939 compétences et 3 039 métiers ESCO | `data/processed/skills/`, données partagées par l'équipe |
| 468 lignes de vocabulaire absent d'ESCO | `src/cv_analysis/extra_terms.txt` |

Le lexique se construit en mémoire au premier appel, en quelques secondes. Rien n'est donc enregistré ici.

Entraîner un modèle demanderait des centaines de CV annotés, que l'équipe n'a pas. Si un modèle est
ajouté plus tard, ce dossier recevra son script de téléchargement, pas ses poids.
