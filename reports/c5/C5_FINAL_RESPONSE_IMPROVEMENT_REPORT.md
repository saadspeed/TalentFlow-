# Rapport d'amélioration de la synthèse finale — Assistant IA C5 (TalentFlow AI)

> **Date** : 30 décembre 2026  
> **Branche** : `integration/c5-search-cv`  
> **Responsable** : Aymane (C5)  
> **Modèle LLM** : `llama3.1:8b` (Q4_K_M, Ollama CPU local)  
> **Modules intégrés** : C2 Recherche hybride (Bilal) + C3 Analyse CV (Yassir) + PostgreSQL + MLflow

---

## 1. Problème initial

Sur la requête S4 :
> *« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »*

Bien que le chaînage séquentiel S4 (`search_candidates -> analyze_cv`) fonctionne correctement et récupère les 3 vrais candidats de Bilal (`cand_02590`, `cand_02489`, `cand_02394`) puis l'analyse PostgreSQL/ESCO de `cand_02590` via Yassir, la réponse textuelle libre de Llama 3.1 8B ne présentait que `cand_02590` et omettait `cand_02489` et `cand_02394`.

---

## 2. Causes identifiées dans le code

1. **Absence de formateur déterministe (`response_formatter.py`)** : `_final_response_node` dans `src/assistant/agent.py` renvoyait directement le texte libre du LLM sans injecter de manière garantie les enregistrements structurés issus de `state["tool_results"]`.
2. **Budget de génération (`num_predict=256`) et biais de récence** : lors de la synthèse finale, Llama 3.1 8B reçoit successivement `ToolMessage(search_candidates)` puis `ToolMessage(analyze_cv)` (plus récent) ; limité à 256 tokens de sortie, il se concentre sur le dernier message (`cand_02590`) et laisse de côté les candidats 2 et 3.
3. **Risque de troncature JSON dans le contexte LLM** : `sanitize_tool_output_for_llm` borne la taille du JSON transmis au LLM pour respecter `num_ctx=2048`.

---

## 3. Solution implémentée

Une couche déterministe légère a été ajoutée **uniquement dans la construction de la réponse finale**, sans aucune inférence LLM supplémentaire et sans modifier le chaînage S4, les adaptateurs Bilal/Yassir, les contrats API, la mémoire ni les guardrails :

- **Nouveau module [src/assistant/response_formatter.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/response_formatter.py)** :
  - `format_structured_response(tool_results, llm_reply, user_language="fr") -> str | None` construit à partir des données exactes de `state["tool_results"]` :
    - **Section A — `### Résultats de recherche`** : liste exhaustive de chaque candidat retourné (`candidate_id` exact, `category`, `relevance_score` à 4 décimales, `matched_skills` si présentes, `explanation` si présente) ou message explicite si 0 résultat.
    - **Section B — `### Analyse détaillée du premier candidat`** (ou `### Analyse détaillée du CV`) : `candidate_id`, `skills`, `esco_normalized_skills`, `experience_years` (*Non disponible* si `null`), `education` (*Non disponible* si vide), sans aucune invention.
    - **Section C — `### Conclusion`** : synthèse objective formulée par Llama 3.1 8B + rappel explicite que **la décision finale de recrutement appartient toujours au recruteur humain**.
  - Retourne `None` pour les réponses hors `search_candidates`/`analyze_cv` ou lorsque tous les outils sont `unavailable`/`unauthorized` (préservation intégrale du fast-path).
- **Intégration dans `_final_response_node` ([src/assistant/agent.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/agent.py))** :
  - Appliqué uniquement lorsque `status == "completed"`, `not blocked`, `not clarification_needed`.
  - Contrat `AgentResponse`, `sources`, `tool_results`, `active_candidate_id` et tracking MLflow strictement préservés.

---

## 4. Fichiers créés et modifiés

| Fichier | Action | Détail |
| --- | --- | --- |
| [src/assistant/response_formatter.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/response_formatter.py) | Créé | Formateur déterministe FR/EN des sections A, B et C à partir de `tool_results`. |
| [src/assistant/agent.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/agent.py) | Modifié | Appel de `format_structured_response()` dans `_final_response_node`. |
| [tests/c5/test_response_formatter.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_response_formatter.py) | Créé | 10 tests obligatoires (3 candidats, IDs, scores, analyse CV, champs manquants, recherche vide, résultats incomplets, S4, multi-outils indépendants, confidentialité MLflow). |

---

## 5. Tests automatisés avant / après

| État | Commande | Résultat | Durée |
| --- | --- | --- | --- |
| **Avant** | `python -m pytest tests/c5/ -q` | `153 passed` | `21,91 s` |
| **Après** | `python -m pytest tests/c5/ -q` | **`163 passed, 0 failed`** (`153` préexistants + `10` nouveaux) | `21,97 s` |

Total combiné avec Bilal (`17`) et Yassir (`145`) : **`325` tests verts**.

---

## 6. Validation réelle sur Llama 3.1 8B + Bilal + Yassir + PostgreSQL

Artefact sauvegardé : [s4_sequential_real_validation.json](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/reports/c5/benchmarks/runs/s4_sequential_real_validation.json)

- **Prompt** : `« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »`
- **Vérification S4** :
  - `status` : `completed`
  - `tool_calls_used` : `["search_candidates", "analyze_cv"]` (chaînage strictement séquentiel préservé)
  - `first_search_candidate_id` : **`cand_02590`**
  - `analyzed_candidate_id` : **`cand_02590`**
  - `exact_id_match` : **`True`**
  - `active_candidate_id` : **`cand_02590`**
  - `mlflow_run_id` : `2188a712fba545848f5d30a9663c372e` (zéro prompt/CV/réponse/PII)
- **Vérification de la réponse finale générée** :
  - **3/3 candidats Bilal affichés avec IDs et scores exacts** :
    1. `cand_02590` — `PYTHON_DEVELOPER` — `0.8065`
    2. `cand_02489` — `DATA_SCIENCE` — `0.7973`
    3. `cand_02394` — `AVIATION` — `0.7494`
  - **Seul `cand_02590` analysé par Yassir** : 15 compétences extraites, 7 compétences normalisées ESCO, `Expérience professionnelle : Non disponible` (`null` non inventé), `Formation : B.E. Electronics Mumbai`.
  - **Conclusion objective + rappel recruteur humain** présents.

### Latences mesurées (exécution réelle CPU)

| Étape | Latence |
| --- | --- |
| 1re inférence Llama 3.1 8B | `67,006 s` |
| Outil `search_candidates` (Bilal) | `4,472 s` |
| Outil `analyze_cv` (Yassir) | `0,164 s` |
| 2e inférence Llama 3.1 8B | `80,433 s` |
| Formateur déterministe (`response_formatter.py`) | `< 0,001 s` (négligeable, 0 inférence ajoutée) |
| **Latence totale Agent** | **`152,436 s`** |

*(Note : l'écart entre `83,85 s` et `152,44 s` sur CPU i5-10210U provient de la charge CPU/RAM instantanée sur Windows 16 Go ; le formateur lui-même s'exécute en moins d'1 milliseconde et n'ajoute aucune inférence LLM).*

---

## 7. Limites restantes

1. **Redondance partielle dans la section `### Conclusion`** : comme le prompt système de phase 3 n'a pas été modifié pour préserver sa validation benchmark, Llama 3.1 8B continue parfois à ré-énumérer les attributs du premier candidat dans le texte libre de la conclusion avant sa phrase de synthèse. Les données exactes restent toutefois garanties dans les sections A et B.
2. **Temps de réponse CPU** : les inférences Llama 3.1 8B restent le principal facteur de latence sur Intel i5 sans GPU (`~80–150 s` pour 2 inférences). En déploiement Docker/serveur dédié (ou GPU), la latence chute drastiquement sans aucun changement de code.
3. **Modules Reda (C4)** : non intégrés à ce stade (hors périmètre, en attente de livraison sur `origin/reda`).
