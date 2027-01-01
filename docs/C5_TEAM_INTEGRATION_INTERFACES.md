# TalentFlow AI — Interfaces d'intégration équipe (Phase 5 — C5)

Ce document précise les interfaces Python et HTTP prêtes dans `src/assistant/adapters/` pour brancher les 6 modules métier des camarades sans modifier l'agent LangGraph.

## 1. État réel des 8 outils

| Outil | Module | État actuel | Mode de connexion |
|---|---|---|---|
| `get_job` | Module 1 (Offres) | **Connecté (PostgreSQL réel)** | `PostgresGetJobAdapter` |
| `list_jobs` | Module 1 (Offres) | **Connecté (PostgreSQL réel)** | `PostgresListJobsAdapter` |
| `search_candidates` | Module 2 (C2) | **Indisponible** (`UnavailableToolAdapter`) | `POST /api/search` ou `CallableToolAdapter` |
| `analyze_cv` | Module 3 (C3) | **Indisponible** (`UnavailableToolAdapter`) | `GET /api/candidates/{candidate_id}/analysis` ou `CallableToolAdapter` |
| `match_candidate` | Module 4 (C4) | **Indisponible** (`UnavailableToolAdapter`) | `POST /api/matching` ou `CallableToolAdapter` |
| `recommend_candidates` | Module 5 (C4) | **Indisponible** (`UnavailableToolAdapter`) | `GET /api/recommendations/{job_id}?limit={top_k}` ou `CallableToolAdapter` |
| `generate_interview` | Module 6 | **Indisponible** (`UnavailableToolAdapter`) | `POST /api/interviews/generate` ou `CallableToolAdapter` |
| `get_recruitment_status` | Module 8 | **Indisponible** (`UnavailableToolAdapter`) | `GET /api/tracking?job_id={job_id}` ou `CallableToolAdapter` |

> **Statut Phase 5** : **Partielle (préparée, en attente des livrables C2–C4 / M6 / M8)**. Conformément à la règle d'intégrité, la Phase 5 ne sera déclarée entièrement terminée qu'une fois les 8 outils réellement connectés et testés.

## 2. Enveloppe et statuts standardisés (`ToolResult`)

Tout adaptateur retourne un `ToolResult` (`src/assistant/tool_contracts.py`) avec un statut explicite parmi :
- `success` / `ok` : données réelles vérifiées retournées.
- `partial` : résultats incomplets (ex. certains champs manquants).
- `unavailable` : module non livré ou service distant injoignable (l'agent ne doit **jamais** présenter cela comme un succès métier ni inventer de données).
- `not_found` : entité inexistante.
- `validation_error` : arguments invalides.
- `execution_error` : erreur interne du module métier.
- `unauthorized` : accès refusé (HTTP 401/403 ou `PermissionError`).

## 3. Branchement lors de la livraison d'un module

```python
from src.assistant.adapters import AdapterRegistry, CallableToolAdapter, build_teammate_http_adapters

# Option A : branchement Python direct
registry.register(CallableToolAdapter("search_candidates", c2_search_fn))

# Option B : branchement HTTP vers les endpoints FastAPI des camarades
for adapter in build_teammate_http_adapters("http://backend:8000").values():
    registry.register(adapter)
```
