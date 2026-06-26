"""
MLOps Sentinel — Alert Rules.

Configurable alert threshold rules for drift, performance, and data quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.common.constants import AlertSeverity, AlertType


@dataclass
class AlertRule:
    """A single alert rule configuration."""

    name: str
    alert_type: AlertType
    metric: str
    threshold: float
    operator: str = ">"  # >, <, >=, <=, ==
    severity: AlertSeverity = AlertSeverity.WARNING
    enabled: bool = True
    description: str = ""


# Default alert rules
DEFAULT_RULES: list[AlertRule] = [
    AlertRule(
        name="data_drift_warning",
        alert_type=AlertType.DRIFT,
        metric="drift_score",
        threshold=0.15,
        operator=">=",
        severity=AlertSeverity.WARNING,
        description="Data drift score exceeds warning threshold",
    ),
    AlertRule(
        name="data_drift_critical",
        alert_type=AlertType.DRIFT,
        metric="drift_score",
        threshold=0.30,
        operator=">=",
        severity=AlertSeverity.CRITICAL,
        description="Data drift score exceeds critical threshold",
    ),
    AlertRule(
        name="accuracy_degradation",
        alert_type=AlertType.PERFORMANCE,
        metric="accuracy_degradation_pct",
        threshold=0.05,
        operator=">=",
        severity=AlertSeverity.WARNING,
        description="Accuracy degraded more than 5% from baseline",
    ),
    AlertRule(
        name="accuracy_critical",
        alert_type=AlertType.PERFORMANCE,
        metric="accuracy_degradation_pct",
        threshold=0.10,
        operator=">=",
        severity=AlertSeverity.CRITICAL,
        description="Accuracy degraded more than 10% from baseline",
    ),
    AlertRule(
        name="missing_data_warning",
        alert_type=AlertType.DATA_QUALITY,
        metric="missing_pct",
        threshold=5.0,
        operator=">=",
        severity=AlertSeverity.WARNING,
        description="Missing data exceeds 5%",
    ),
    AlertRule(
        name="missing_data_critical",
        alert_type=AlertType.DATA_QUALITY,
        metric="missing_pct",
        threshold=20.0,
        operator=">=",
        severity=AlertSeverity.CRITICAL,
        description="Missing data exceeds 20%",
    ),
]


def evaluate_rules(
    metrics: dict[str, float],
    rules: list[AlertRule] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate alert rules against current metrics.

    Args:
        metrics: Current metric values as key-value pairs.
        rules: Alert rules to evaluate (uses defaults if None).

    Returns:
        List of triggered rule results.
    """
    rules = rules or DEFAULT_RULES
    triggered = []

    for rule in rules:
        if not rule.enabled:
            continue

        value = metrics.get(rule.metric)
        if value is None:
            continue

        is_triggered = _check_threshold(value, rule.threshold, rule.operator)

        if is_triggered:
            triggered.append({
                "rule_name": rule.name,
                "alert_type": rule.alert_type,
                "severity": rule.severity,
                "metric": rule.metric,
                "value": value,
                "threshold": rule.threshold,
                "operator": rule.operator,
                "description": rule.description,
            })

    return triggered


def _check_threshold(value: float, threshold: float, operator: str) -> bool:
    """Check if a value exceeds a threshold based on operator."""
    ops = {
        ">": lambda v, t: v > t,
        "<": lambda v, t: v < t,
        ">=": lambda v, t: v >= t,
        "<=": lambda v, t: v <= t,
        "==": lambda v, t: v == t,
    }
    return ops.get(operator, lambda v, t: False)(value, threshold)
