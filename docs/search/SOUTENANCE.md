# Guide de soutenance — Module 2 (Recherche intelligente NLP)

**Étudiant :** Bilal El Mouden (Camarade 2)
**Projet :** TalentFlow AI — Moteur de recherche hybride des candidatures

---

## 1. Explication simple du module

Le moteur de recherche permet à un recruteur de décrire le profil recherché en langage naturel (français ou anglais), par exemple : *« Développeur Python avec SQL et expérience backend »*.
Il combine deux approches complémentaires :
1. **Recherche lexicale (BM25Okapi)** : trouve les correspondances exactes de compétences techniques (`Python`, `C++`, `C#`, `.NET`, `Node.js`, `Power BI`, `Docker`, `AWS`).
2. **Recherche sémantique (`intfloat/multilingual-e5-base` + FAISS)** : comprend le sens, les synonymes et le multilingue FR/EN.
3. **Fusion hybride** : combine les deux scores normalisés pour produire un classement Top K pertinent et explicable.

## 2. Différence entre Recherche (Module 2) et Matching (Module 4)

| Critère | Recherche (Module 2 — Bilal) | Matching (Module 4 — Reda) |
|---|---|---|
| Entrée | Requête libre courte du recruteur | Offre d'emploi complète structurée + CV |
| Objectif | Retrouver rapidement le Top K pertinent | Mesurer l'adéquation fine candidat–offre |
| Score | Score de pertinence de recherche | Score de compatibilité / compétences manquantes |
| Vitesse | Faible latence sur tout le corpus (FAISS) | Analyse détaillée par paire offre–candidat |

## 3. Formules essentielles

- **BM25Okapi** :
  $$\text{BM25}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
  avec $k_1 = 1.5$ (saturation de fréquence) et $b = 0.75$ (normalisation par longueur de CV).
- **Similarité cosinus via produit scalaire FAISS (`IndexFlatIP`)** :
  Pour des vecteurs normalisés L2 ($\|u\|_2 = \|v\|_2 = 1$), $\cos(u, v) = u \cdot v$.
- **Fusion hybride pondérée** :
  $$\text{score}_{\text{hybride}} = \alpha \cdot \tilde{s}_{\text{sem}} + (1 - \alpha) \cdot \tilde{s}_{\text{bm25}}$$
  où $\tilde{s}$ est la normalisation min-max sur $[0, 1]$ protégée contre les divisions par zéro.
- **RRF (Reciprocal Rank Fusion)** :
  $$\text{RRF}(d) = \frac{\alpha}{k + r_{\text{sem}}(d)} + \frac{1 - \alpha}{k + r_{\text{bm25}}(d)}, \quad k = 60$$
- **Recall@K** (critère principal) : $\frac{|\text{Top } K \cap \text{Pertinents}|}{|\text{Pertinents}|}$.
- **Precision@K** : $\frac{|\text{Top } K \cap \text{Pertinents}|}{K}$.

## 4. Script oral de 3 minutes

> « Bonjour. Dans TalentFlow AI, je suis responsable du module 2 : le moteur de recherche intelligente de candidatures. L'objectif est qu'un recruteur puisse taper une requête libre en français ou en anglais et obtenir rapidement le Top K des CV les plus pertinents, sans jamais décider automatiquement d'une embauche.
> Pour y parvenir, j'ai conçu une architecture hybride. D'abord, un moteur lexical **BM25Okapi** avec une tokenisation adaptée aux CV qui préserve les termes techniques sensibles comme `C++`, `C#`, `.NET` ou `Node.js`. Ensuite, un moteur sémantique basé sur le modèle partagé de l'équipe **`intfloat/multilingual-e5-base`** (768 dimensions), avec les préfixes obligatoires `query:` et `passage:`, la normalisation L2 et le découpage avec chevauchement pour les CV longs. Les vecteurs sont indexés localement dans **FAISS (`IndexFlatIP`)**.
> Les deux classements sont fusionnés par score pondéré normalisé — et comparés avec **Reciprocal Rank Fusion**. J'expose le tout via la fonction `search_candidates()` conforme au Contrat C pour l'assistant LLM d'Ayman, ainsi que le router FastAPI `POST /api/search` adapté au frontend de Saad. L'ensemble est couvert par des tests unitaires et d'intégration pytest, et évalué sur 30 requêtes FR/EN séparées en validation et test. »

## 5. 30 questions possibles du professeur avec réponses courtes

1. **Pourquoi combiner BM25 et E5 ?** — BM25 excelle sur les acronymes et technologies exactes ; E5 capte le sens, les synonymes et le multilingue FR/EN.
2. **Pourquoi `intfloat/multilingual-e5-base` ?** — Modèle multilingue performant, 768 dimensions, open source, local (aucune fuite de CV) et partagé avec le module 4.
3. **À quoi servent `query:` et `passage:` ?** — E5 a été entraîné de façon asymétrique ; omettre ces préfixes dégrade fortement la qualité du retrieval.
4. **Pourquoi normaliser les vecteurs L2 ?** — Pour que le produit scalaire dans `IndexFlatIP` soit exactement égal à la similarité cosinus.
5. **Pourquoi `IndexFlatIP` plutôt que HNSW/IVF ?** — Sur ~2 647 CV (quelques milliers de vecteurs), la recherche exacte prend quelques millisecondes sans approximation.
6. **Comment gérez-vous les CV > 512 tokens ?** — Découpage (chunking) avec fenêtre de 448 tokens et chevauchement de 64 tokens, puis agrégation MAX par `candidate_id`.
7. **Comment évitez-vous les doublons si un CV a plusieurs segments ?** — `mapping.json` relie chaque vecteur à son `candidate_id`, et la recherche agrège par maximum sur chaque candidat.
8. **Que fait le paramètre `k1` dans BM25 ?** — Il contrôle la saturation de fréquence d'un mot dans un document.
9. **Que fait le paramètre `b` dans BM25 ?** — Il contrôle la pénalité liée à la longueur du document par rapport à la moyenne.
10. **Pourquoi ne pas supprimer la ponctuation globalement ?** — Cela détruirait `C++`, `C#`, `.NET`, `Node.js` et `CI/CD`.
11. **Comment gérez-vous les divisions par zéro dans la fusion ?** — Si `max == min`, la normalisation retourne `1.0` (si positif) ou `0.0` (si nul).
12. **Qu'est-ce que RRF ?** — Une fusion basée sur les rangs ($1/(k+r)$), insensible à l'échelle des scores bruts.
13. **Comment choisissez-vous `alpha` ?** — Par balayage sur un split de validation séparé du split de test.
14. **Quelle est la différence entre validation et test ?** — La validation sert à régler les hyperparamètres (`alpha`) ; le test mesure la généralisation finale sans fuite.
15. **Quelle est votre métrique principale ?** — Recall@5, selon le plan d'équipe, complétée par Precision@5/10, MRR et NDCG@10.
16. **Pourquoi ne pas utiliser les sorties du moteur comme vérité terrain ?** — Ce serait circulaire et biaiserait totalement l'évaluation.
17. **Que faites-vous sans annotations humaines complètes ?** — On prépare un gabarit CSV d'annotation et on distingue clairement l'évaluation indirecte provisoire par catégorie.
18. **Comment détectez-vous un index FAISS obsolète ?** — Via `metadata.json` (version de schéma, modèle, dimension, nombre de candidats et empreinte SHA-256 du corpus).
19. **Pourquoi ne pas publier `faiss.index` sur GitHub ?** — Ce sont des artefacts binaires volumineux générés localement à partir des CV privés ; seul le code de construction est versionné.
20. **Comment protégez-vous la vie privée des candidats ?** — Exécution 100 % locale sans API externe, utilisation des CV déjà anonymisés, aucun texte complet de CV dans les logs/notebooks.
21. **Le moteur prend-il une décision de recrutement ?** — Non, il assiste le recruteur en classant et expliquant les correspondances.
22. **Comment évitez-vous les biais discriminatoires ?** — Aucun filtre ni critère sensible (genre, âge, origine) n'est exploité.
23. **Comment fonctionne l'API FastAPI ?** — Router autonome `APIRouter` exposant `POST /api/search` avec validation Pydantic et gestion des codes 422/503/500.
24. **Pourquoi un adaptateur pour `relevance_score` ?** — Le Contrat C interne utilise `score`, alors que le frontend de Saad attend `relevance_score`.
25. **Comment réutiliser votre encodeur dans le module 4 ?** — Via `get_shared_embedding_engine()`, singleton qui ne charge le modèle qu'une seule fois.
26. **Comment gérer un filtre `years_experience` quand la donnée manque ?** — Ne jamais l'inventer ; exclure le profil uniquement lorsque le filtre est activé.
27. **Comment rendre le classement déterministe ?** — Tri secondaire systématique par `candidate_id` croissant en cas d'égalité.
28. **Quelle est la latence cible ?** — Quelques millisecondes pour BM25/FAISS et quelques dizaines de ms sur CPU pour l'encodage E5 de la requête.
29. **Quelles limites identifiez-vous ?** — Absence actuelle d'annotations humaines définitives, CPU uniquement en local, et extraction structurée du module 3 encore en intégration.
30. **Quelles perspectives d'amélioration ?** — Annotations humaines complètes, reranking cross-encoder multilingue léger, et intégration complète avec les compétences normalisées ESCO du module 3.
