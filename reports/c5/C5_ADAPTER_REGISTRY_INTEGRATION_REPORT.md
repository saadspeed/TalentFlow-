# TalentFlow AI — Rapport d'intégration du registre d'adaptateurs C5

> **Date** : 30 décembre 2026  
> **Branche** : `integration/c5-search-cv`  
> **Responsable** : Aymane (C5)  
> **Modèle LLM** : `llama3.1:8b` (Q4_K_M, Ollama CPU local)  
> **Base de données** : PostgreSQL 16 Docker

---

## 1. État initial

L'appel direct à `create_default_registry().list_statuses()` retournait :
- `get_job` : `connected`
- `list_jobs` : `connected`
- `search_candidates`, `analyze_cv`, `match_candidate`, `recommend_candidates`, `generate_interview`, `get_recruitment_status` : `unavailable`

Alors même que les modules de **Bilal (C2 — Recherche)** et **Yassir (C3 — Analyse CV)** étaient déjà fusionnés, montés dans `backend/main.py` et validés dans le scénario S4.

---

## 2. Cause exacte du problème

1. **Injection manuelle dans les scripts S4** : `scripts/c5_bilal_yassir_e2e.py` enregistrait manuellement `search_candidates` et `analyze_cv` sur `TestClient(app)` au lieu de passer par `create_default_registry()`.
2. **Variables d'environnement non configurées et non chargées** : `TALENTFLOW_INTERNAL_API_URL` et `TALENTFLOW_ENABLED_HTTP_TOOLS` étaient absentes de `.env` et de l'environnement shell, et `registry.py` ne chargeait pas `.env` via `load_dotenv()`.
3. **Absence de vérification réelle de disponibilité** : l'ancienne logique marquait potentiellement les 6 outils HTTP comme `connected` dès qu'une chaîne non vide était passée dans `TALENTFLOW_INTERNAL_API_URL`, sans vérifier que l'URL était valide, que le serveur FastAPI était joignable ni quelles routes métier existaient réellement.

---

## 3. Architecture avant / après

### Avant
```mermaid
flowchart LR
    ENV["TALENTFLOW_INTERNAL_API_URL (non vérifié)"] --> REG["create_default_registry()"]
    REG -->|Si vide| ALL_UN["6 outils HTTP = unavailable"]
    REG -->|Si défini| BLIND["Marque aveuglément les outils connected sans sonde"]
```

### Après
```mermaid
flowchart LR
    ENV["Variables d'env (.env / OS)\nTALENTFLOW_INTERNAL_API_URL\nTALENTFLOW_ENABLED_HTTP_TOOLS"] --> VAL["Validation URL http/https\n+ Liste blanche outils"]
    VAL --> PROBE["Sonde réelle GET {api_url}/openapi.json\n(timeout 2s)"]
    PROBE -->|Échec / Timeout / JSON invalide| FALLBACK["6 outils HTTP = UnavailableToolAdapter"]
    PROBE -->|200 OK| MATCH["Comparaison paths OpenAPI réels\nvs HTTP_TOOL_OPENAPI_ROUTES"]
    MATCH -->|Route présente & autorisée| HTTP["HttpToolAdapter (connected)\nsearch_candidates, analyze_cv"]
    MATCH -->|Route absente| UN["UnavailableToolAdapter (unavailable)\n4 outils Reda C4"]
    PG["PostgreSQL SQL paramétré"] --> JOBS["get_job, list_jobs (connected)"]
```

---

## 4. Fichiers créés et modifiés

| Fichier | Action | Rôle |
| --- | --- | --- |
| [src/assistant/config.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/config.py) | Modifié | Centralisation des variables HTTP (`internal_api_url`, `enabled_http_tools`, `http_adapter_timeout`, `http_probe_timeout`) sans URL codée en dur. |
| [src/assistant/adapters/registry.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/adapters/registry.py) | Modifié | Validation URL, filtrage liste blanche, sonde réelle `/openapi.json` (`probe_available_http_tools`), connexion automatique uniquement des routes réellement live. |
| [.env.c5.example](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/.env.c5.example) | Modifié | Documentation des variables `TALENTFLOW_INTERNAL_API_URL`, `TALENTFLOW_ENABLED_HTTP_TOOLS`, `TALENTFLOW_HTTP_TIMEOUT`, `TALENTFLOW_HTTP_PROBE_TIMEOUT`. |
| [tests/c5/test_adapter_registry.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_adapter_registry.py) | Créé | 10 tests unitaires et d'intégration couvrant tous les cas de Phase 3. |
| [scripts/c5_validate_default_registry.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/scripts/c5_validate_default_registry.py) | Créé | Validation live avec vrai serveur `uvicorn` (`127.0.0.1:8001`), `create_default_registry()`, 4 outils réels et S4 sur Llama 3.1 8B. |

---

## 5. Configuration des variables d'environnement (sans secrets)

```env
# Développement Windows (avec uvicorn sur le port 8001) :
TALENTFLOW_INTERNAL_API_URL=http://127.0.0.1:8001

# Intégration Docker Compose (réseau interne) :
# TALENTFLOW_INTERNAL_API_URL=http://backend:8000

# Optionnel : restreindre explicitement les outils HTTP autorisés (sinon toutes les routes livrées détectées via OpenAPI)
TALENTFLOW_ENABLED_HTTP_TOOLS=search_candidates,analyze_cv
TALENTFLOW_HTTP_TIMEOUT=30.0
TALENTFLOW_HTTP_PROBE_TIMEOUT=2.0
```

---

## 6. État réel des 8 outils (vérifié via `create_default_registry().list_statuses()` sur `uvicorn` live)

| # | Outil | Route / Source vérifiée | Statut retourné |
| --- | --- | --- | --- |
| 1 | `get_job` | PostgreSQL `job_offers` | **`connected`** |
| 2 | `list_jobs` | PostgreSQL `job_offers` | **`connected`** |
| 3 | `search_candidates` | `POST /api/search` (Bilal C2) | **`connected`** |
| 4 | `analyze_cv` | `GET /api/candidates/{candidate_id}/analysis` (Yassir C3) | **`connected`** |
| 5 | `match_candidate` | `POST /api/matching` (Reda C4 — absente) | **`unavailable`** |
| 6 | `recommend_candidates` | `GET /api/recommendations/{job_id}` (Reda C4 — absente) | **`unavailable`** |
| 7 | `generate_interview` | `POST /api/interviews/generate` (Reda C4 — absente) | **`unavailable`** |
| 8 | `get_recruitment_status` | `GET /api/tracking` (Reda C4 — absente) | **`unavailable`** |

---

## 7. Tests exécutés et résultats

- **Compilation** : `python -m py_compile src/assistant/config.py src/assistant/adapters/registry.py` -> **exit `0`**.
- **Suite C5 complète** : `python -m pytest tests/c5/ -q` -> **`173 passed in 23.76s`** (`163` préexistants + `10` nouveaux tests dans `tests/c5/test_adapter_registry.py`, `0` échec).

---

## 8. Validation réelle (Phase 4 — `uvicorn` + PostgreSQL + Ollama `llama3.1:8b` + MLflow)

Artefact sauvegardé : [c5_default_registry_real_validation.json](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/reports/c5/benchmarks/runs/c5_default_registry_real_validation.json)

### 8.1 Exécution directe des 4 outils via `create_default_registry()` (zéro injection manuelle)

| Outil | Statut | Latence | Résultat réel vérifié |
| --- | --- | --- | --- |
| `list_jobs` | `ok` | `0,026 s` | `total = 849` offres PostgreSQL |
| `get_job` (`job_00001`) | `ok` | `0,019 s` | `Sales Specialist` |
| `search_candidates` (`développeur Python`, `top_k=3`) | `success` | `20,53 s` (1er appel froid E5+FAISS) | `cand_02590`, `cand_02587`, `cand_02394` |
| `analyze_cv` (`cand_02233`) | `success` | `10,075 s` (1er appel froid ESCO) | `13` compétences extraites |

### 8.2 Scénario S4 réel via `create_default_registry()`

- **Prompt** : `« Trouve trois développeurs Python, puis analyse le CV du premier candidat. »`
- **Statut** : `completed`
- **Outils exécutés** : `["search_candidates", "analyze_cv"]` (`0,636 s` Bilal HTTP + `0,393 s` Yassir HTTP)
- **Correspondance exacte** : `first_search_candidate_id == analyzed_candidate_id == "cand_02590"` (`exact_id_match = True`)
- **3/3 candidats présents dans la réponse finale structurée** : `cand_02590` (`0.8065`), `cand_02489` (`0.7973`), `cand_02394` (`0.7494`) (`all_3_candidates_in_reply = True`)
- **Sources conservées** : `cand_02590`, `cand_02489`, `cand_02394`
- **Mémoire active** : `active_candidate_id = "cand_02590"`
- **Latence totale Agent (à chaud)** : **`77,355 s`** (`14,48 s` 1re inférence + `1,03 s` outils HTTP + `61,826 s` 2e inférence)
- **MLflow Run ID** : `8cc71708e2a6446b883e2f68f0041de1` (zéro prompt/CV/réponse/PII)

---

## 9. Problèmes encore dépendants des camarades

- **Reda (C4)** : les 4 modules (`match_candidate`, `recommend_candidates`, `generate_interview`, `get_recruitment_status`) ne sont pas encore livrés sur `origin/reda`. Dès qu'ils seront montés dans `backend/main.py` avec leurs routes OpenAPI contractuelles, `create_default_registry()` les détectera et les connectera automatiquement.
- **Saad (C1)** : authentification JWT commune (en attendant, `X-Recruiter-Id` est limité au mode dev et `ASSISTANT_API_TOKEN` protège le mode production).

---

## 10. Prochaine étape recommandée

1. Ajouter `TALENTFLOW_INTERNAL_API_URL=http://127.0.0.1:8001` dans ton `.env` local lors du lancement de `uvicorn backend.main:app --port 8001` (et `http://backend:8000` dans le futur `docker-compose.yml` collectif).
2. Après ton accord, commiter proprement ces corrections C5 et préparer la Pull Request vers `main` en coordination avec Bilal et Yassir.

---

## Annexe — Contenu complet des fichiers Python modifiés

### A. `src/assistant/config.py`

```python
"""Centralized portable configuration for TalentFlow AI Assistant.

All connection URLs and runtime parameters can be overridden through
environment variables so the same code works on Windows development setups
and inside Linux Docker containers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AssistantConfig:
    """Configuration of the local or remote LLM and AI assistant."""

    app_name: str = "TalentFlow AI"
    app_version: str = "0.2.0"

    # LLM configuration
    model_name: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "llama3.1:8b")
    )
    base_url: str = field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        )
    )

    # Generation parameters (frozen from Phase 3 Llama 3.1 8B optimization)
    temperature: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0)
    )
    num_ctx: int = field(
        default_factory=lambda: _env_int("LLM_NUM_CTX", 2048)
    )
    num_predict: int = field(
        default_factory=lambda: _env_int("LLM_NUM_PREDICT", 256)
    )
    seed: int = field(
        default_factory=lambda: _env_int("LLM_SEED", 42)
    )

    # Hardware and execution
    num_thread: int = field(
        default_factory=lambda: _env_int("LLM_NUM_THREAD", 6)
    )
    timeout: float = field(
        default_factory=lambda: _env_float("LLM_TIMEOUT", 180.0)
    )
    keep_alive: str = field(
        default_factory=lambda: os.getenv("LLM_KEEP_ALIVE", "15m")
    )

    # Assistant configuration
    default_language: str = field(
        default_factory=lambda: os.getenv("ASSISTANT_DEFAULT_LANGUAGE", "fr")
    )
    max_tool_calls: int = field(
        default_factory=lambda: _env_int("ASSISTANT_MAX_TOOL_CALLS", 5)
    )
    max_history_messages: int = field(
        default_factory=lambda: _env_int("ASSISTANT_MAX_HISTORY_MESSAGES", 10)
    )

    # Teammate HTTP business adapter configuration (no hardcoded URLs)
    internal_api_url: str = field(
        default_factory=lambda: os.getenv("TALENTFLOW_INTERNAL_API_URL", "").strip()
    )
    enabled_http_tools: str = field(
        default_factory=lambda: os.getenv("TALENTFLOW_ENABLED_HTTP_TOOLS", "").strip()
    )
    http_adapter_timeout: float = field(
        default_factory=lambda: _env_float("TALENTFLOW_HTTP_TIMEOUT", 30.0)
    )
    http_probe_timeout: float = field(
        default_factory=lambda: _env_float("TALENTFLOW_HTTP_PROBE_TIMEOUT", 2.0)
    )

    # Security & privacy
    debug: bool = field(
        default_factory=lambda: _env_bool("ASSISTANT_DEBUG", False)
    )
    log_personal_data: bool = False

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if not self.base_url.strip():
            raise ValueError("Ollama base URL cannot be empty.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Invalid temperature.")

        if self.num_ctx <= 0:
            raise ValueError("Context window must be positive.")

        if not 0 < self.num_predict < self.num_ctx:
            raise ValueError("Invalid maximum output tokens.")

        if self.timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if self.num_thread <= 0:
            raise ValueError("Thread count must be positive.")

        if self.max_tool_calls <= 0:
            raise ValueError("Invalid maximum tool calls.")

        if self.max_history_messages <= 0:
            raise ValueError("Invalid history limit.")

        if self.http_adapter_timeout <= 0:
            raise ValueError("HTTP adapter timeout must be positive.")

        if self.http_probe_timeout <= 0:
            raise ValueError("HTTP probe timeout must be positive.")

        if self.log_personal_data:
            raise ValueError("Logging personal data is forbidden by policy.")

    def with_overrides(self, **kwargs: Any) -> AssistantConfig:
        """Return a validated copy of this configuration with overridden fields."""
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)


# Shared default configuration instance
config = AssistantConfig()
```

### B. `src/assistant/adapters/registry.py`

```python
"""Injectable adapter registry for all 8 TalentFlow AI assistant tools.

Automatically connects PostgreSQL adapters (`get_job`, `list_jobs`) and probes
the configured internal FastAPI service (`TALENTFLOW_INTERNAL_API_URL`) via
`/openapi.json` to connect ONLY the teammate HTTP adapters whose routes are
actually live and authorized. Never marks an unreachable or unmounted tool as
`connected`.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable
from urllib.parse import urlparse

from dotenv import load_dotenv
import httpx

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)
from src.assistant.tool_contracts import TOOL_REGISTRY, ToolResult

logger = logging.getLogger(__name__)

# Canonical mapping between C5 HTTP tools and their live FastAPI OpenAPI routes.
HTTP_TOOL_OPENAPI_ROUTES: dict[str, tuple[str, str]] = {
    "search_candidates": ("post", "/api/search"),
    "analyze_cv": ("get", "/api/candidates/{candidate_id}/analysis"),
    "match_candidate": ("post", "/api/matching"),
    "recommend_candidates": ("get", "/api/recommendations/{job_id}"),
    "generate_interview": ("post", "/api/interviews/generate"),
    "get_recruitment_status": ("get", "/api/tracking"),
}


def _is_valid_http_url(url: str) -> bool:
    """Return True iff *url* is a well-formed http:// or https:// base URL."""
    cleaned = (url or "").strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def probe_available_http_tools(
    api_url: str,
    timeout: float = 2.0,
    http_client: Any | None = None,
) -> set[str]:
    """Probe `{api_url}/openapi.json` and return only tools whose routes are live.

    Returns an empty set if the URL is invalid, the server is unreachable, the
    probe times out, or the response is not a valid OpenAPI JSON document.
    """
    if not _is_valid_http_url(api_url):
        logger.warning("Invalid TALENTFLOW_INTERNAL_API_URL ignored: %r", api_url)
        return set()

    openapi_url = f"{api_url.rstrip('/')}/openapi.json"
    try:
        requester = http_client.request if http_client is not None else httpx.request
        resp = requester("GET", openapi_url, timeout=timeout)
    except (httpx.TimeoutException, TimeoutError):
        logger.warning("HTTP probe timed out for %s", openapi_url)
        return set()
    except Exception as exc:
        logger.warning("HTTP probe failed for %s (%s)", openapi_url, type(exc).__name__)
        return set()

    if getattr(resp, "status_code", None) != 200:
        logger.warning(
            "HTTP probe returned status %s for %s",
            getattr(resp, "status_code", None),
            openapi_url,
        )
        return set()

    try:
        payload = resp.json()
    except Exception:
        logger.warning("HTTP probe received invalid JSON from %s", openapi_url)
        return set()

    if not isinstance(payload, dict) or not isinstance(payload.get("paths"), dict):
        logger.warning("HTTP probe received malformed OpenAPI schema from %s", openapi_url)
        return set()

    paths = payload["paths"]
    available: set[str] = set()
    for tool_name, (method, route_path) in HTTP_TOOL_OPENAPI_ROUTES.items():
        route_spec = paths.get(route_path)
        if isinstance(route_spec, dict) and method in {k.lower() for k in route_spec.keys()}:
            available.add(tool_name)
    return available


class AdapterRegistry:
    """Central registry mapping canonical tool names to executable adapters."""

    def __init__(self, adapters: dict[str, ToolAdapter] | None = None) -> None:
        self._adapters: dict[str, ToolAdapter] = {}
        if adapters:
            for adapter in adapters.values():
                self.register(adapter)

    def register(self, adapter: ToolAdapter) -> None:
        if adapter.tool_name not in TOOL_REGISTRY:
            raise ValueError(f"Cannot register unknown tool: {adapter.tool_name}")
        self._adapters[adapter.tool_name] = adapter

    def get(self, tool_name: str) -> ToolAdapter:
        if tool_name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool: {tool_name}")
        if tool_name in self._adapters:
            return self._adapters[tool_name]
        contract = TOOL_REGISTRY[tool_name]
        return UnavailableToolAdapter(
            tool_name=tool_name,
            module_label=contract.module,
        )

    def execute(self, tool_name: str, validated_arguments: dict[str, Any]) -> ToolResult:
        adapter = self.get(tool_name)
        return adapter.execute(validated_arguments)

    def list_statuses(self) -> dict[str, str]:
        """Return whether each canonical tool has a live adapter or is unavailable."""
        statuses: dict[str, str] = {}
        for name in TOOL_REGISTRY:
            adapter = self.get(name)
            statuses[name] = (
                "unavailable"
                if isinstance(adapter, UnavailableToolAdapter)
                else "connected"
            )
        return statuses


def _parse_enabled_http_tools(raw_value: str | None) -> set[str]:
    """Parse and whitelist comma-separated HTTP tool names from configuration."""
    if not raw_value:
        return set()
    parsed: set[str] = set()
    for token in raw_value.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in HTTP_TOOL_OPENAPI_ROUTES:
            logger.warning("Ignoring unknown tool in TALENTFLOW_ENABLED_HTTP_TOOLS: %r", name)
            continue
        parsed.add(name)
    return parsed


def create_default_registry(
    connection_factory: Callable[[], Any] | None = None,
    database_url: str | None = None,
    internal_api_url: str | None = None,
    enabled_http_tools: set[str] | None = None,
    http_timeout: float | None = None,
    probe_timeout: float | None = None,
    http_client: Any | None = None,
    verify_service: bool = True,
) -> AdapterRegistry:
    """Build the default registry: PostgreSQL for jobs, verified HTTP adapters for live modules."""
    from src.assistant.adapters.http_adapter import build_teammate_http_adapters

    load_dotenv()

    registry = AdapterRegistry()
    registry.register(
        PostgresGetJobAdapter(
            connection_factory=connection_factory,
            **{"database_url": database_url},
        )
    )
    registry.register(
        PostgresListJobsAdapter(
            connection_factory=connection_factory,
            **{"database_url": database_url},
        )
    )

    api_url = (
        internal_api_url
        if internal_api_url is not None
        else os.getenv("TALENTFLOW_INTERNAL_API_URL", "")
    ).strip()

    if enabled_http_tools is None:
        allowed_tools = _parse_enabled_http_tools(os.getenv("TALENTFLOW_ENABLED_HTTP_TOOLS", ""))
    else:
        allowed_tools = {t for t in enabled_http_tools if t in HTTP_TOOL_OPENAPI_ROUTES}

    effective_http_timeout = (
        http_timeout
        if http_timeout is not None
        else float(os.getenv("TALENTFLOW_HTTP_TIMEOUT", "30.0") or 30.0)
    )
    effective_probe_timeout = (
        probe_timeout
        if probe_timeout is not None
        else float(os.getenv("TALENTFLOW_HTTP_PROBE_TIMEOUT", "2.0") or 2.0)
    )

    http_adapters: dict[str, ToolAdapter] = {}
    if api_url and _is_valid_http_url(api_url):
        live_tools = (
            probe_available_http_tools(
                api_url=api_url,
                timeout=effective_probe_timeout,
                http_client=http_client,
            )
            if verify_service
            else set(HTTP_TOOL_OPENAPI_ROUTES.keys())
        )
        if live_tools:
            built = build_teammate_http_adapters(
                base_url=api_url,
                timeout=effective_http_timeout,
                http_client=http_client,
            )
            for tool_name in live_tools:
                if not allowed_tools or tool_name in allowed_tools:
                    http_adapters[tool_name] = built[tool_name]
    elif api_url:
        logger.warning("Invalid internal API URL configured; HTTP adapters disabled.")

    for name, contract in TOOL_REGISTRY.items():
        if name in {"get_job", "list_jobs"}:
            continue
        if name in http_adapters:
            registry.register(http_adapters[name])
        else:
            registry.register(
                UnavailableToolAdapter(
                    tool_name=name,
                    module_label=contract.module,
                )
            )
    return registry
```
