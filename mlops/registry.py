"""MLflow 3.x Model Registry & reproducible manifest lifecycle manager (Module 9).

Uses MLflow Model Registry Aliases (`candidate`, `validated`, `deployed`,
`previous_deployed`, `archived`) and lightweight JSON manifests for Ollama/Llama
models so large weights (4.9 GB) are NEVER duplicated.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal

import mlflow
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from mlops.config import config
from mlops.governance import GovernanceEvaluation


LifecycleAlias = Literal["candidate", "validated", "deployed", "archived"]


class ModelManifest(BaseModel):
    """Reproducible model descriptor without duplicating binary weights."""

    model_config = ConfigDict(extra="forbid")

    registered_name: str
    model_version_tag: str
    module: str
    runtime_provider: str = "ollama"
    model_identifier: str
    ollama_digest: str | None = None
    quantization_level: str | None = None
    parameter_size: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)
    prompt_profile: str | None = None
    git_commit: str
    dvc_raw_md5: str = "unknown"
    dvc_processed_md5: str = "unknown"
    dataset_sha256: str
    evaluation_run_id: str
    metrics_summary: dict[str, float] = Field(default_factory=dict)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )


class ModelRegistryManager:
    """Manage model versions, promotion gates, aliases, and rollback in MLflow 3.x."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        manifests_dir: Path | None = None,
        client: MlflowClient | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri or config.tracking_uri
        self.manifests_dir = manifests_dir or config.manifests_dir
        self.client = client or MlflowClient(tracking_uri=self.tracking_uri)

    def save_manifest(self, manifest: ModelManifest) -> Path:
        """Persist reproducible JSON manifest locally (portable, no weights)."""
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        path = (
            self.manifests_dir
            / f"{manifest.registered_name}_{manifest.model_version_tag}.json"
        )
        path.write_text(
            json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    def _ensure_registered_model(self, name: str, description: str = "") -> None:
        try:
            self.client.get_registered_model(name)
        except Exception:
            self.client.create_registered_model(name=name, description=description)

    def register_candidate(self, manifest: ModelManifest) -> dict[str, Any]:
        """Register a real evaluated model version with alias `candidate`."""
        manifest_path = self.save_manifest(manifest)

        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            self._ensure_registered_model(
                manifest.registered_name,
                description=f"TalentFlow AI ({manifest.module}) reproducible model registry",
            )
            mv = self.client.create_model_version(
                name=manifest.registered_name,
                source=f"runs:/{manifest.evaluation_run_id}/manifest",
                run_id=manifest.evaluation_run_id,
                tags={
                    "module": manifest.module,
                    "model_version_tag": manifest.model_version_tag,
                    "ollama_digest": manifest.ollama_digest or "n/a",
                    "quantization": manifest.quantization_level or "n/a",
                    "git_commit": manifest.git_commit,
                    "dataset_sha256": manifest.dataset_sha256,
                    "manifest_file": manifest_path.name,
                },
            )
            version_str = str(mv.version)
            self.client.set_registered_model_alias(
                name=manifest.registered_name,
                alias="candidate",
                version=version_str,
            )
            return {
                "registered": True,
                "name": manifest.registered_name,
                "version": version_str,
                "alias": "candidate",
                "manifest_path": str(manifest_path),
                "error": None,
            }
        except Exception as exc:
            return {
                "registered": False,
                "name": manifest.registered_name,
                "version": None,
                "alias": None,
                "manifest_path": str(manifest_path),
                "error": f"{type(exc).__name__}: {exc}",
            }

    def promote(
        self,
        registered_name: str,
        version: str,
        target_alias: LifecycleAlias,
        governance: GovernanceEvaluation | None = None,
    ) -> dict[str, Any]:
        """Promote a version to `validated`, `deployed`, or `archived` with strict gates."""
        if target_alias in {"validated", "deployed"}:
            if governance is None or not governance.passed:
                reasons = governance.blocking_reasons if governance else ["Governance evaluation required."]
                raise PermissionError(
                    f"Promotion to '{target_alias}' blocked by governance: {reasons}"
                )

        previous_deployed: str | None = None
        if target_alias == "deployed":
            try:
                current = self.client.get_model_version_by_alias(
                    registered_name, "deployed"
                )
                if str(current.version) != str(version):
                    previous_deployed = str(current.version)
                    self.client.set_registered_model_alias(
                        name=registered_name,
                        alias="previous_deployed",
                        version=previous_deployed,
                    )
            except Exception:
                pass

        self.client.set_registered_model_alias(
            name=registered_name,
            alias=target_alias,
            version=str(version),
        )
        return {
            "name": registered_name,
            "version": str(version),
            "alias": target_alias,
            "previous_deployed": previous_deployed,
        }

    def rollback(self, registered_name: str) -> dict[str, Any]:
        """Roll back `deployed` alias to `previous_deployed` and archive faulty version."""
        try:
            prev = self.client.get_model_version_by_alias(
                registered_name, "previous_deployed"
            )
        except Exception as exc:
            raise ValueError(
                f"No 'previous_deployed' version available for rollback of '{registered_name}'."
            ) from exc

        rolled_back_from: str | None = None
        try:
            curr = self.client.get_model_version_by_alias(registered_name, "deployed")
            rolled_back_from = str(curr.version)
        except Exception:
            pass

        self.client.set_registered_model_alias(
            name=registered_name,
            alias="deployed",
            version=str(prev.version),
        )
        if rolled_back_from and rolled_back_from != str(prev.version):
            self.client.set_registered_model_alias(
                name=registered_name,
                alias="archived",
                version=rolled_back_from,
            )

        return {
            "name": registered_name,
            "deployed_version": str(prev.version),
            "archived_version": rolled_back_from,
        }
