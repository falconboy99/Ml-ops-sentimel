"""
MLOps Sentinel — Monitoring Report Generator.

Generates comprehensive HTML/JSON monitoring reports combining
drift, performance, and data quality results.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.common.logger import get_logger

logger = get_logger(__name__)

REPORTS_DIR = Path("reports")


def generate_monitoring_report(
    drift_results: dict[str, Any],
    performance_results: dict[str, Any] | None = None,
    quality_results: dict[str, Any] | None = None,
    concept_drift_results: dict[str, Any] | None = None,
    model_name: str = "unknown",
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> dict[str, Any]:
    """Generate a comprehensive monitoring report.

    Args:
        drift_results: Data drift detection results.
        performance_results: Performance monitoring results.
        quality_results: Data quality check results.
        concept_drift_results: Concept drift results.
        model_name: Name of the monitored model.
        window_start: Start of the monitoring window.
        window_end: End of the monitoring window.

    Returns:
        Comprehensive report dictionary.
    """
    now = datetime.utcnow()

    report = {
        "report_id": f"report-{now.strftime('%Y%m%d-%H%M%S')}",
        "model_name": model_name,
        "generated_at": now.isoformat(),
        "window": {
            "start": window_start.isoformat() if window_start else None,
            "end": window_end.isoformat() if window_end else None,
        },
        "summary": {
            "overall_status": "healthy",
            "drift_detected": False,
            "performance_degraded": False,
            "data_quality_issues": False,
            "concept_drift_detected": False,
            "action_required": False,
        },
        "drift": drift_results,
        "performance": performance_results,
        "data_quality": quality_results,
        "concept_drift": concept_drift_results,
    }

    # Determine overall status
    if drift_results and drift_results.get("is_drifted"):
        report["summary"]["drift_detected"] = True
        report["summary"]["overall_status"] = "warning"
        report["summary"]["action_required"] = True

    if performance_results and performance_results.get("is_degraded"):
        report["summary"]["performance_degraded"] = True
        report["summary"]["overall_status"] = "critical"
        report["summary"]["action_required"] = True

    if quality_results and quality_results.get("has_issues"):
        report["summary"]["data_quality_issues"] = True
        if quality_results.get("n_critical", 0) > 0:
            report["summary"]["overall_status"] = "critical"
            report["summary"]["action_required"] = True

    if concept_drift_results and concept_drift_results.get("is_drifted"):
        report["summary"]["concept_drift_detected"] = True
        report["summary"]["overall_status"] = "critical"
        report["summary"]["action_required"] = True

    logger.info(
        "monitoring_report_generated",
        report_id=report["report_id"],
        status=report["summary"]["overall_status"],
        action_required=report["summary"]["action_required"],
    )

    return report


def save_report_json(report: dict[str, Any], output_dir: Path | None = None) -> str:
    """Save monitoring report as JSON."""
    output_dir = output_dir or REPORTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{report['report_id']}.json"
    filepath = output_dir / filename

    with open(filepath, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("report_saved", path=str(filepath))
    return str(filepath)
