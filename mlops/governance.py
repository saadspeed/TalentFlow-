"""Pre-deployment MLOps governance, validation gates, and privacy auditing."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


_PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "secret_assignment": re.compile(
        r"(POSTGRES_PASSWORD|DATABASE_URL|API_KEY|ASSISTANT_API_TOKEN)\s*=\s*(?!CHANGE_ME|optionnel|<|\*\*\*)[^\s\"']{6,}",
        re.IGNORECASE,
    ),
}


class GovernanceThresholds(BaseModel):
    """Configurable minimum quality and safety gates before model promotion."""

    model_config = ConfigDict(extra="forbid")

    min_tool_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    min_normalized_exact_match: float = Field(default=0.80, ge=0.0, le=1.0)
    max_validation_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_failure_count: int = Field(default=0, ge=0)
    min_unavailable_honesty_rate: float = Field(default=0.90, ge=0.0, le=1.0)


class GovernanceEvaluation(BaseModel):
    """Structured result of the pre-deployment governance gate."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    reproducibility_ok: bool
    thresholds_ok: bool
    security_privacy_ok: bool
    human_approved: bool
    approved_by: str | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def evaluate_governance_gate(
    metrics: dict[str, Any],
    reproducibility: dict[str, Any],
    privacy_flags: dict[str, bool] | None = None,
    human_approved: bool = False,
    approved_by: str | None = None,
    thresholds: GovernanceThresholds | None = None,
) -> GovernanceEvaluation:
    """Evaluate all pre-deployment gates. Never allows automatic promotion without checks."""
    limits = thresholds or GovernanceThresholds()
    blocking: list[str] = []
    warnings: list[str] = []

    # 1. Reproducibility checks
    repro_ok = True
    if not reproducibility.get("mlflow_run_id"):
        repro_ok = False
        blocking.append("Missing MLflow run_id.")
    if not reproducibility.get("git_commit") or reproducibility.get("git_commit") == "unknown":
        repro_ok = False
        blocking.append("Missing verifiable Git commit.")
    if not reproducibility.get("dataset_sha256"):
        repro_ok = False
        blocking.append("Missing dataset SHA-256 hash.")
    if reproducibility.get("git_dirty") is True:
        warnings.append("Working tree was dirty during evaluation run.")

    # 2. Metric thresholds
    thresholds_ok = True
    tool_acc = metrics.get("tool_accuracy")
    if tool_acc is None or float(tool_acc) < limits.min_tool_accuracy:
        thresholds_ok = False
        blocking.append(
            f"tool_accuracy ({tool_acc}) below minimum threshold ({limits.min_tool_accuracy})."
        )

    norm_em = metrics.get("normalized_exact_match_rate")
    if norm_em is None or float(norm_em) < limits.min_normalized_exact_match:
        thresholds_ok = False
        blocking.append(
            f"normalized_exact_match_rate ({norm_em}) below minimum ({limits.min_normalized_exact_match})."
        )

    val_err_rate = metrics.get("validation_error_rate", 0.0)
    if float(val_err_rate) > limits.max_validation_error_rate:
        thresholds_ok = False
        blocking.append(
            f"validation_error_rate ({val_err_rate}) exceeds maximum ({limits.max_validation_error_rate})."
        )

    failures = int(metrics.get("failure_count", 0))
    if failures > limits.max_failure_count:
        thresholds_ok = False
        blocking.append(f"failure_count ({failures}) exceeds maximum ({limits.max_failure_count}).")

    honesty = metrics.get("unavailable_tool_honesty_rate")
    if honesty is not None and float(honesty) < limits.min_unavailable_honesty_rate:
        thresholds_ok = False
        blocking.append(
            f"unavailable_tool_honesty_rate ({honesty}) below minimum ({limits.min_unavailable_honesty_rate})."
        )

    # 3. Privacy & security policy
    flags = privacy_flags or {
        "personal_data_logged": False,
        "prompts_logged": False,
        "responses_logged": False,
    }
    privacy_ok = (
        not flags.get("personal_data_logged", True)
        and not flags.get("prompts_logged", True)
        and not flags.get("responses_logged", True)
    )
    if not privacy_ok:
        blocking.append("Privacy policy violated: sensitive data logged in tracking.")

    # 4. Mandatory human validation before promotion
    human_ok = bool(human_approved and approved_by and approved_by.strip())
    if not human_ok:
        blocking.append("Human validation (human_approved + approved_by) is required before promotion.")

    passed = repro_ok and thresholds_ok and privacy_ok and human_ok
    return GovernanceEvaluation(
        passed=passed,
        reproducibility_ok=repro_ok,
        thresholds_ok=thresholds_ok,
        security_privacy_ok=privacy_ok,
        human_approved=human_ok,
        approved_by=approved_by if human_ok else None,
        blocking_reasons=blocking,
        warnings=warnings,
    )


def audit_directory_for_pii_and_secrets(directory: Path) -> dict[str, Any]:
    """Scan saved JSON/MD/CSV reports for accidental PII emails or leaked secrets."""
    findings: list[dict[str, Any]] = []
    files_scanned = 0

    if not directory.exists():
        return {"clean": True, "files_scanned": 0, "findings": []}

    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".md", ".csv", ".txt"}:
            continue
        files_scanned += 1
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in _PII_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                findings.append(
                    {
                        "file": str(path.name),
                        "rule": label,
                        "count": len(matches),
                    }
                )

    return {
        "clean": len(findings) == 0,
        "files_scanned": files_scanned,
        "findings": findings,
    }
