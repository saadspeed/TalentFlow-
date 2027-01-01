# TalentFlow AI — Rapport final Performances & MLOps (Module 9 — C5)

> **Date** : 1er janvier 2027  
> **Branche** : `integration/c5-final`  
> **Commit testé** : `d7aa2c1` (+ [interview_llm.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/services/interview_llm.py))  
> **Modèle LLM** : `llama3.1:8b` (Q4_K_M, `temperature=0.0`, `num_ctx=2048`, `num_thread=6`, `keep_alive=15m`)

---

## 1. Latences réelles des 8 outils (commit `d7aa2c1`, caches chauds vs froids)

| Outil | Latence à froid | Latence à chaud (réelle) | Gain cache |
| --- | --- | --- | --- |
| `list_jobs` | `0,091 s` | `0,022 s` | — |
| `get_job` | `0,026 s` | `0,014 s` | — |
| `search_candidates` | `14,967–20,06 s` | **`0,081 s`** | **×185–247** |
| `analyze_cv` | `8,263–9,122 s` | **`0,047 s`** | **×175–194** |
| `match_candidate` | `85,4 s` | **`2,606 s`** | **×33** |
| `recommend_candidates` | `530,364 s` | **`3,494–3,581 s`** | **×148–152** |
| `get_recruitment_status` | `16,037 s` | **`0,037 s`** | — |
| `generate_interview` | `> 180 s` | `255,623 s` (CPU i5) | — |

**Statistiques agrégées sur les 8 exécutions de `c5_all_8_tools_real_proof.json`** :
- Moyenne : **`35,638 s`** (tirée par `generate_interview` `255,623 s` sur CPU)
- Médiane : **`3,05 s`**
- Maximum (`P100`) : **`255,623 s`** (`generate_interview` CPU)
- Taux de réussite : **`8/8 (100 %)`**

---

## 2. Nouveaux runs MLflow enregistrés (1er janv. 2027, privacy-by-design)

| Expérience | Run Name | Run ID réel | Métrique principale |
| --- | --- | --- | --- |
| `TalentFlow-Search` | `bilal_c2_rebuilt_faiss_d7aa2c1` | **`c68353e5f39f424bb8afa8833bde6953`** | `latency_seconds: 14.967`, `error_rate: 0.0` |
| `TalentFlow-Recommendation` | `reda_c5_recommendations_warm_d7aa2c1` | **`1257967a5bfd402fb58e6511d59b8897`** | `latency_seconds: 3.494`, `error_rate: 0.0` |
| `TalentFlow-Interview` | `saad_m6_interview_5q_d7aa2c1` | **`135dd6d2e19248dbac1ccb61a1ffab23`** | `latency_seconds: 255.623`, `error_rate: 0.0` |
| `TalentFlow-C5-Agent` | `c5_all_8_tools_real_proof_d7aa2c1` | **`21f7f91e0cb04c6f9573cf5c15a80e00`** | `task_success_rate: 1.0`, `agent_tool_calls_count: 8`, `agent_error_count: 0` |

- **Model Registry** : `talentflow-llama31-8b` v1 maintenu en statut **`candidate`**.
- **Confidentialité** : zéro prompt, réponse, CV, PII ou secret dans MLflow.
- **DVC** : local uniquement.

---

## 3. Benchmarks & estimation de durée

- **Datasets SHA-256 intacts** :
  - `development.json` (70 scénarios) : `95bc56d4755755eecc7065b725af1798de8c4d355901654cf7194d889a8ebde8`
  - `test.json` (30 scénarios réservés) : `1099d32cd6629e308b6e2e0b5bc6d4a5ffae3bf5f37b4de6b16c6bfe3b2b1dc3`
- **Durée estimée du benchmark `development.json` complet (70 scénarios)** sur Intel i5-10210U CPU : **`~35 à 55 minutes`** (`~30–45 s`/scénario à chaud).
- **Jeu `test.json` réservé** : non ré-exécuté sans autorisation explicite.
