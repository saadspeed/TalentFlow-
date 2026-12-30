"""Global MLOps monitoring separating technical health, AI quality, and business evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MonitoringThresholds(BaseModel):
    """Configurable alert thresholds for technical and AI quality monitoring."""

    model_config = ConfigDict(extra="forbid")

    max_avg_latency_seconds: float = Field(default=60.0, gt=0.0)
    max_p95_latency_seconds: float = Field(default=120.0, gt=0.0)
    max_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_timeout_count: int = Field(default=0, ge=0)
    min_tool_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    max_validation_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    min_samples_for_drift: int = Field(default=100, ge=1)


class MonitoringAlert(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer: Literal["technical", "ai_quality", "business"]
    severity: Literal["warning", "critical"]
    metric: str
    message: str


class MonitoringReport(BaseModel):
    """Structured monitoring snapshot across the 3 distinct MLOps layers."""

    model_config = ConfigDict(extra="forbid")

    overall_status: Literal["healthy", "degraded", "critical"]
    technical: dict[str, Any]
    ai_quality: dict[str, Any]
    business_evaluation: dict[str, Any]
    alerts: list[MonitoringAlert] = Field(default_factory=list)


def evaluate_monitoring_snapshot(
    services: dict[str, bool],
    adapter_statuses: dict[str, str],
    technical_metrics: dict[str, Any],
    ai_quality_metrics: dict[str, Any],
    business_sample_count: int = 0,
    thresholds: MonitoringThresholds | None = None,
) -> MonitoringReport:
    """Evaluate technical, AI quality, and business monitoring layers honestly."""
    limits = thresholds or MonitoringThresholds()
    alerts: list[MonitoringAlert] = []

    # 1. Technical monitoring
    down_services = [name for name, ok in services.items() if not ok]
    for svc in down_services:
        alerts.append(
            MonitoringAlert(
                layer="technical",
                severity="critical" if svc in {"ollama", "postgres"} else "warning",
                metric=f"service_{svc}",
                message=f"Service '{svc}' is unavailable.",
            )
        )

    avg_lat = technical_metrics.get("average_latency_seconds")
    if avg_lat is not None and float(avg_lat) > limits.max_avg_latency_seconds:
        alerts.append(
            MonitoringAlert(
                layer="technical",
                severity="warning",
                metric="average_latency_seconds",
                message=f"Average latency ({avg_lat}s) exceeds threshold ({limits.max_avg_latency_seconds}s).",
            )
        )

    p95_lat = technical_metrics.get("p95_latency_seconds")
    if p95_lat is not None and float(p95_lat) > limits.max_p95_latency_seconds:
        alerts.append(
            MonitoringAlert(
                layer="technical",
                severity="warning",
                metric="p95_latency_seconds",
                message=f"P95 latency ({p95_lat}s) exceeds threshold ({limits.max_p95_latency_seconds}s).",
            )
        )

    timeouts = int(technical_metrics.get("timeout_count", 0))
    if timeouts > limits.max_timeout_count:
        alerts.append(
            MonitoringAlert(
                layer="technical",
                severity="critical",
                metric="timeout_count",
                message=f"Timeouts detected ({timeouts}).",
            )
        )

    connected_tools = [k for k, v in adapter_statuses.items() if v == "connected"]
    unavailable_tools = [k for k, v in adapter_statuses.items() if v != "connected"]

    # 2. AI quality monitoring
    tool_acc = ai_quality_metrics.get("tool_accuracy")
    if tool_acc is not None and float(tool_acc) < limits.min_tool_accuracy:
        alerts.append(
            MonitoringAlert(
                layer="ai_quality",
                severity="critical",
                metric="tool_accuracy",
                message=f"Tool accuracy ({tool_acc}) below threshold ({limits.min_tool_accuracy}).",
            )
        )

    val_err = ai_quality_metrics.get("validation_error_rate")
    if val_err is not None and float(val_err) > limits.max_validation_error_rate:
        alerts.append(
            MonitoringAlert(
                layer="ai_quality",
                severity="warning",
                metric="validation_error_rate",
                message=f"Validation error rate ({val_err}) exceeds threshold ({limits.max_validation_error_rate}).",
            )
        )

    # 3. Business evaluation & drift (honest: never claim drift without enough samples)
    drift_status = (
        "insufficient_data"
        if business_sample_count < limits.min_samples_for_drift
        else "ready_for_analysis"
    )
    business_eval = {
        "sample_count": business_sample_count,
        "min_samples_for_drift": limits.min_samples_for_drift,
        "drift_detection_status": drift_status,
        "note": (
            "Volume insuffisant pour mesurer une dérive de données ou de performance métier."
            if drift_status == "insufficient_data"
            else "Volume suffisant pour analyse statistique de dérive."
        ),
    }

    has_critical = any(a.severity == "critical" for a in alerts)
    has_warning = any(a.severity == "warning" for a in alerts)
    overall: Literal["healthy", "degraded", "critical"] = (
        "critical" if has_critical else ("degraded" if has_warning else "healthy")
    )

    return MonitoringReport(
        overall_status=overall,
        technical={
            "services": services,
            "connected_tools": connected_tools,
            "unavailable_tools": unavailable_tools,
            **technical_metrics,
        },
        ai_quality=dict(ai_quality_metrics),
        business_evaluation=business_eval,
        alerts=alerts,
    )
