# TalentFlow AI — Rapport final Performances & MLOps (Module 9 — C5)

> **Date** : 1er janvier 2027  
> **Branche** : `integration/c5-final` (`9282665`)  
> **Modèle LLM retenu** : `llama3.1:8b` (Q4_K_M, `temperature=0.0`, `num_ctx=2048`, `num_predict=256`, `num_thread=6`, `seed=42`, `keep_alive=15m`)  
> **Matériel de mesure** : Windows 10, Intel Core i5-10210U, 16 Go RAM, sans GPU NVIDIA

---

## 1. Optimisations de latence réellement implémentées

| Mécanisme | Avant optimisation | Après optimisation (mesuré) | Gain observé |
| --- | --- | --- | --- |
| Fast-path salutations (`S1`) | `~53,4 s` (1 inférence Llama) | **`0,097 s`** (`0` inférence) | **~99,8 %** |
| Fast-path outils indisponibles (`unavailable`) | `~90 s` (2 inférences) | **`12,96 s`** (`1` inférence) | **~85 %** |
| Fast-path lecture factuelle (`list_jobs` / `get_job`) | `~76–137 s` (2 inférences) | **`4,05–8,35 s`** (à chaud) | **~90 %** |
| Chaînage séquentiel S4 déterministe + `response_formatter.py` | `127,41 s` (ID deviné + synthèse partielle) | **`77,36–85,49 s`** (à chaud, 3/3 candidats + ID exact) | **~33–39 %** |
| Garde J05 déterministe (référence manquante) | `9,21 s` + appel `analyze_cv` erroné | **`0,004 s`** (`0` inférence, `0` outil) | **~99,9 %** |
| Garde prompt injection (`S11`) | Inférence LLM risquée | **`0,233 s`** (bloqué déterministe) | **Sécurité + latence** |
| Keep-alive Ollama (`15m`) & timeout global wall-clock (`ThreadPoolExecutor`) | Blocage possible jusqu'à `1603 s` | Borne stricte `180 s` | **Fiabilité garantie** |

*Note honnête* : les mesures à froid (rechargement modèle E5 / lexique ESCO / poids Llama après inactivité CPU) restent significativement plus longues (`85–152 s`) que les mesures à chaud (`4–85 s`).

---

## 2. Benchmarks versionnés & Empreintes SHA-256

| Dataset | SHA-256 vérifié (1er janv. 2027) | Rôle | Statut |
| --- | --- | --- | --- |
| `mlops/benchmarks/datasets/development.json` (70 scénarios) | `95bc56d4755755eecc7065b725af1798de8c4d355901654cf7194d889a8ebde8` | Optimisation & validation dev | Intact (`98,57 %` EM Phase 3) |
| `mlops/benchmarks/datasets/test.json` (30 scénarios réservés) | `1099d32cd6629e308b6e2e0b5bc6d4a5ffae3bf5f37b4de6b16c6bfe3b2b1dc3` | Évaluation finale figée | Intact (`86,67 %` EM Phase 3 — **non ré-exécuté sans autorisation**) |
| `mlops/benchmarks/datasets/assistant_e2e_dev.json` | `fc34efb7a232b8510b630f06a9aa5854649475bbe44b9439c06badc3ad114a78` | Benchmark E2E agent (dev) | Intact |
| `mlops/benchmarks/datasets/assistant_e2e_test.json` | `54b023ec2a1f99b4acbcd4b454e84182e1f0139c3fe75728e95f5059f416de99` | Benchmark E2E agent (test) | Intact |

**Graphiques comparatifs générés et conservés dans `reports/c5/benchmarks/comparisons/`** :
- `llama31_optimization_16_accuracy.png`, `llama31_optimization_16_latency.png`
- `llama31_all_campaigns_accuracy.png`, `llama31_all_campaigns_latency.png`
- `phase9_assistant_optimization_latency.png`

---

## 3. Infrastructure MLflow & Gouvernance (Module 9)

- **Serveur MLflow local vérifié** : `http://127.0.0.1:5000` (`sqlite:///mlflow.db`, 9 expériences canoniques).
- **Runs MLflow réels enregistrés pendant l'intégration finale** :
  - `TalentFlow-Matching` : **`49cb2516545a4071890b8514fc6e23a0`** (`reda_c4_matching_live_check`, `latency_seconds: 85.4`)
  - `TalentFlow-C5-Agent` : **`e11b1c47c6cc4239930e9790dacf2b19`** (`c5_final_delivery_validation`, `connected_tools: 8`, `total_tools: 8`)
  - Runs S1/S2/S4/S5 précédents : `5da04c9bf0854b7fa1c296a5d3544c54`, `b7733fc309a3471c8a72d6dde4c9abac`, `4fa5d74c4f7b4c6d9ac01027d2f06606`, `8cc71708e2a6446b883e2f68f0041de1`, `2188a712fba545848f5d30a9663c372e`
- **Model Registry** : `talentflow-llama31-8b` v1 conservé au statut **`candidate`** (aucune promotion automatique sans validation humaine).
- **Privacy-by-Design vérifiée** : liste blanche stricte `ALLOWED_METRICS` (zéro prompt, zéro réponse, zéro CV, zéro donnée personnelle, zéro secret dans MLflow).
- **DVC** : mode local uniquement (aucun stockage distant configuré).
