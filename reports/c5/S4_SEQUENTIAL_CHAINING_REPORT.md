# Rapport de correction S4 — Chaînage séquentiel déterministe des outils LangGraph

> **Date** : 30 décembre 2026  
> **Branche** : `integration/c5-search-cv`  
> **Modèle LLM** : `llama3.1:8b` (Q4_K_M, Ollama CPU local)  
> **Modules intégrés** : C2 Recherche hybride (Bilal) + C3 Analyse CV (Yassir) + C5 Assistant LangGraph & MLOps (Aymane)

---

## 1. Problème initial (S4)

Pour le prompt utilisateur :
> *« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »*

Avant correction, `_tool_validation_node` et `_tool_execution_node` dans `src/assistant/agent.py` acceptaient et exécutaient en lot tous les `tool_calls` émis par `llama3.1:8b` au premier tour. Le modèle pouvait ainsi émettre simultanément `search_candidates(...)` et `analyze_cv(candidate_id="cand_00001")` avec un identifiant deviné, sans attendre les résultats réels du moteur de recherche de Bilal.

---

## 2. Solution technique dans l'orchestration LangGraph

La garantie est implémentée **directement dans le graphe LangGraph (`StateGraph`)** et ne repose pas uniquement sur le prompt système :

1. **État typé (`src/assistant/state.py`)** :
   - Ajout du champ `pending_chained_action: str | None` dans `AgentState` (initialisé à `None` dans `create_initial_state()`).
2. **Détection déterministe de la dépendance (`_entity_resolution_node` dans `src/assistant/agent.py`)** :
   - Détection FR/EN via `_is_search_then_analyze_first(latest_text)` (verbe de recherche + verbe/objet d'analyse CV + référence ordinale au premier/meilleur résultat) -> positionne `pending_chained_action = "analyze_first_search_candidate"`.
3. **Interdiction d'exécution simultanée (`_tool_validation_node` dans `src/assistant/agent.py`)** :
   - Si le LLM émet simultanément `search_candidates` et `analyze_cv` alors qu'une dépendance séquentielle existe ou que le `candidate_id` fourni à `analyze_cv` ne figure pas dans les identifiants connus de la conversation (`candidate_mentions`, `active_candidate_id`, `sources`) :
     - L'appel prématuré `analyze_cv` est **supprimé** du lot avant validation/exécution.
     - Le dernier `AIMessage` est aligné sur le lot filtré (pour ne laisser aucun `tool_call_id` orphelin dans l'historique Ollama/LangChain).
     - Seul `search_candidates` est exécuté au tour 1.
   - Les appels multi-outils indépendants avec identifiants explicites (ex. `get_job(job_00001)` + `analyze_cv(cand_02233)`) restent inchangés et s'exécutent dans le même lot.
4. **Extraction déterministe et étape 2 (`_tool_execution_node` + `_route_after_execution` dans `src/assistant/agent.py`)** :
   - Une fois `search_candidates` terminé, `_tool_execution_node` inspecte le résultat réel de Bilal :
     - Si `status` n'est pas `ok`/`success` (ex. `unavailable`) -> **aucun appel `analyze_cv`**.
     - Si `results` est vide (`0` candidat) -> **aucun appel `analyze_cv`**.
     - Si `results[0]["candidate_id"]` est absent ou ne respecte pas strictement `^cand_[0-9]{5}$` -> **aucun appel `analyze_cv`**, retour immédiat `status="clarification_needed"`.
     - Si `first_id` est valide et `tool_calls_count < max_tool_calls` -> construction déterministe de l'appel `analyze_cv({"candidate_id": first_id})`, ajout dans `pending_tool_calls`, et transition LangGraph `tool_execution -> tool_validation -> tool_execution -> llm`.
   - `_tool_execution_node` met ensuite à jour `active_candidate_id = first_id` pour préserver la mémoire conversationnelle au tour suivant.
5. **Renforcement prompt (`src/assistant/prompts.py`)** :
   - Ajout d'une consigne concise dans `build_agent_system_prompt()` (sans modifier `SYSTEM_PROMPT_OPTIMIZED` validé en phase 3) rappelant de ne pas deviner de `candidate_id` et de séparer clairement les résultats de recherche de l'analyse du CV.

---

## 3. Fichiers modifiés et créés

| Fichier | Nature | Rôle |
| --- | --- | --- |
| [src/assistant/state.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/state.py) | Modifié | Ajout de `pending_chained_action` dans `AgentState`. |
| [src/assistant/agent.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/agent.py) | Modifié | Détection S4, garde anti-parallèle dans `_tool_validation_node`, chaînage séquentiel déterministe dans `_tool_execution_node`, arête `tool_execution -> tool_validation`. |
| [src/assistant/prompts.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/prompts.py) | Modifié | Rappel de séparation visuelle des résultats chaînés dans `build_agent_system_prompt()`. |
| [tests/c5/test_s4_sequential_chaining.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_s4_sequential_chaining.py) | Créé | 7 tests de régression couvrant tous les cas obligatoires S4. |
| [tests/c5/test_bilal_yassir_integration.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_bilal_yassir_integration.py) | Modifié | Alignement du mock multi-tour (plus besoin d'une inférence LLM intermédiaire). |
| [scripts/c5_bilal_yassir_e2e.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/scripts/c5_bilal_yassir_e2e.py) | Modifié | Ajout du mode `--s4-only` avec pré-chauffage FastAPI et vérification programmatique `first_search_id == analyzed_id`. |

---

## 4. Tests automatisés

- **Compilation** : `.\.venv\Scripts\python.exe -m py_compile src/assistant/agent.py src/assistant/state.py src/assistant/prompts.py` -> **exit `0`**.
- **Suite C5 complète** : `.\.venv\Scripts\python.exe -m pytest tests/c5/ -q` -> **`153 passed in 21.91s`** (146 préexistants + 7 nouveaux tests S4, 0 échec).
- **Couverture des 7 tests S4 (`tests/c5/test_s4_sequential_chaining.py`)** :
  1. `test_s4_1_search_then_analyze_uses_real_first_id` : ordre strict `search_candidates -> analyze_cv` avec `cand_02587`.
  2. `test_s4_2_forbids_simultaneous_search_and_hallucinated_analyze_cv` : blocage d'un appel simultané `[search_candidates, analyze_cv(cand_00001)]` -> seul `cand_02587` analysé.
  3. `test_s4_3_empty_search_never_calls_analyze_cv` : 0 résultat -> `analyze_cv` jamais appelé.
  4. `test_s4_4_unavailable_search_never_calls_analyze_cv` : recherche indisponible -> `analyze_cv` jamais appelé.
  5. `test_s4_5_invalid_candidate_id_from_search_requests_clarification` : ID invalide (`INVALID_99`) -> `analyze_cv` jamais appelé, `clarification_needed=True`.
  6. `test_s4_6_preserves_conversational_memory_after_sequential_chain` : `active_candidate_id` conservé pour le tour 2.
  7. `test_s4_7_preserves_independent_multi_tool_calls` : appels indépendants (`get_job` + `analyze_cv` avec IDs explicites) préservés.

---

## 5. Résultat réel sur Llama 3.1 8B + Bilal + Yassir + PostgreSQL

Artefact sauvegardé : [s4_sequential_real_validation.json](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/reports/c5/benchmarks/runs/s4_sequential_real_validation.json)

- **Prompt** : `« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »`
- **Statut** : `completed`
- **Outils exécutés (ordre exact)** : `["search_candidates", "analyze_cv"]`
- **Top 3 retourné par Bilal (`POST /api/search`)** :
  1. **`cand_02590`** (`PYTHON_DEVELOPER`, `relevance_score: 0.8065`)
  2. `cand_02489` (`DATA_SCIENCE`, `relevance_score: 0.7973`)
  3. `cand_02394` (`AVIATION`, `relevance_score: 0.7494`)
- **Identifiant transmis à Yassir (`GET /api/candidates/{id}/analysis`)** : **`cand_02590`**
- **Correspondance exacte (`first_search_candidate_id == analyzed_candidate_id`)** : **`True`**
- **Résultat réel Yassir / PostgreSQL (`cand_02590`)** : `15` compétences extraites, `7` compétences normalisées ESCO, `experience_years: null` (affiché honnêtement `[Non disponible]`), `education: ["B.E. Electronics Mumbai"]`.
- **Mémoire active mise à jour** : `active_candidate_id = "cand_02590"`.
- **MLflow Run ID** : `946a7cf71be14a2bbd4f99405eaa18ba` (privacy-by-design vérifiée, aucun prompt/CV/réponse loggué).

### Décomposition des latences réelles (serveur chaud)

| Étape | Latence mesurée |
| --- | --- |
| 1re inférence Llama 3.1 8B (sélection outil) | `18,972 s` |
| Outil `search_candidates` (Bilal BM25 + E5 + FAISS) | `0,334 s` |
| Outil `analyze_cv` (Yassir PostgreSQL + ESCO) | `0,065 s` |
| 2e inférence Llama 3.1 8B (synthèse finale) | `64,456 s` |
| **Latence totale Agent (vs `127,41 s` avant correction)** | **`83,851 s` (`-34 %`)** |

---

## 6. Limites connues

1. **Synthèse des 3 candidats vs 1er candidat** : dans sa synthèse limitée à `num_predict=256`, Llama 3.1 8B a détaillé `cand_02590` (recherche + analyse CV) et exposé les 3 sources (`cand_02590`, `cand_02489`, `cand_02394`) dans le champ structuré `sources`, mais n'a pas listé explicitement `cand_02489` et `cand_02394` dans le texte libre.
2. **Démarrage à froid CPU** : si les moteurs Bilal (E5-base) et Yassir (lexique ESCO) ne sont pas pré-chargés au démarrage de FastAPI, leurs ~30–35s de chargement initial s'ajoutent à la latence CPU et peuvent faire approcher le timeout global de 180s. En déploiement FastAPI/Docker, un événement `lifespan` de pré-chauffage évite ce coût à la première requête.
3. **Portée du chaînage déterministe** : la détection actuelle couvre le cas *recherche -> analyse du premier/meilleur candidat* (FR/EN) ; l'extension au *2e candidat* ou au *matching* pourra réutiliser le même mécanisme `pending_chained_action` lorsque les modules de Reda (C4) seront livrés.
