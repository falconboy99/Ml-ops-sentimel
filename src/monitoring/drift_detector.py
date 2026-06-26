"""
MLOps Sentinel — Data Drift Detector.

Uses Evidently AI to detect data drift by comparing production data
against the reference (training) dataset. Supports per-feature analysis.

Usage:
    python -m src.monitoring.drift_detector
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.common.constants import DEFAULT_DRIFT_THRESHOLD, DriftType
from src.common.logger import get_logger
from src.common.metrics import DRIFT_CHECKS_TOTAL, DRIFT_DETECTED, DRIFT_SCORE

logger = get_logger(__name__)


class DriftDetector:
    """Detects data drift using Evidently AI.

    Compares production data against a reference dataset and computes
    per-feature drift scores using statistical tests (KS, PSI, etc.).
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        column_mapping: ColumnMapping | None = None,
        drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
    ) -> None:
        """Initialize the drift detector.

        Args:
            reference_data: Training/validation data as reference.
            column_mapping: Evidently column mapping (features, target, prediction).
            drift_threshold: Threshold for drift detection (0-1).
        """
        self.reference_data = reference_data
        self.column_mapping = column_mapping or ColumnMapping()
        self.drift_threshold = drift_threshold

    def detect_drift(
        self,
        current_data: pd.DataFrame,
        model_name: str = "unknown",
    ) -> dict[str, Any]:
        """Run data drift detection.

        Args:
            current_data: Recent production data to compare against reference.
            model_name: Name for Prometheus metric labels.

        Returns:
            Dict with drift results, per-feature details, and overall score.
        """
        if current_data.empty:
            logger.warning("drift_detection_skipped", reason="empty_current_data")
            return {
                "is_drifted": False,
                "drift_score": 0.0,
                "drift_type": DriftType.DATA,
                "message": "No production data available for drift analysis",
                "feature_drift_details": {},
                "sample_size": 0,
            }

        # Align columns
        common_cols = list(set(self.reference_data.columns) & set(current_data.columns))
        if not common_cols:
            logger.error("drift_detection_failed", reason="no_common_columns")
            return {"is_drifted": False, "drift_score": 0.0, "error": "No common columns"}

        ref_aligned = self.reference_data[common_cols]
        cur_aligned = current_data[common_cols]

        # Run Evidently data drift report
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=ref_aligned,
            current_data=cur_aligned,
            column_mapping=self.column_mapping,
        )

        # Extract results
        report_dict = report.as_dict()
        results = self._parse_drift_results(report_dict)

        # Update Prometheus metrics
        DRIFT_SCORE.labels(model_name=model_name, drift_type="data").set(results["drift_score"])
        DRIFT_DETECTED.labels(model_name=model_name, drift_type="data").set(
            1 if results["is_drifted"] else 0
        )
        DRIFT_CHECKS_TOTAL.labels(
            model_name=model_name,
            drift_type="data",
            result="drifted" if results["is_drifted"] else "ok",
        ).inc()

        logger.info(
            "drift_detection_complete",
            is_drifted=results["is_drifted"],
            drift_score=results["drift_score"],
            sample_size=len(current_data),
            drifted_features=results.get("drifted_features", []),
        )

        return results

    def _parse_drift_results(self, report_dict: dict) -> dict[str, Any]:
        """Parse Evidently report dict into our standardized format."""
        metrics = report_dict.get("metrics", [])

        dataset_drift_result = {}
        feature_drift_details = {}
        drifted_features = []

        for metric in metrics:
            metric_result = metric.get("result", {})

            # Dataset-level drift
            if "dataset_drift" in metric_result:
                dataset_drift_result = metric_result

            # Per-column drift
            if "drift_by_columns" in metric_result:
                for col_name, col_result in metric_result["drift_by_columns"].items():
                    drift_detected = col_result.get("drift_detected", False)
                    feature_drift_details[col_name] = {
                        "drift_detected": drift_detected,
                        "drift_score": col_result.get("drift_score", 0.0),
                        "stattest_name": col_result.get("stattest_name", "unknown"),
                        "stattest_threshold": col_result.get("stattest_threshold", 0.05),
                    }
                    if drift_detected:
                        drifted_features.append(col_name)

        # Overall drift score (fraction of drifted features)
        n_features = len(feature_drift_details)
        n_drifted = len(drifted_features)
        drift_score = n_drifted / n_features if n_features > 0 else 0.0

        is_drifted = dataset_drift_result.get("dataset_drift", drift_score > self.drift_threshold)

        return {
            "is_drifted": is_drifted,
            "drift_score": round(drift_score, 4),
            "drift_type": DriftType.DATA,
            "n_features": n_features,
            "n_drifted_features": n_drifted,
            "drifted_features": drifted_features,
            "feature_drift_details": feature_drift_details,
            "sample_size": 0,  # Set by caller
        }

    def save_report(
        self,
        current_data: pd.DataFrame,
        output_path: str | Path,
    ) -> str:
        """Generate and save an HTML drift report.

        Args:
            current_data: Production data.
            output_path: Path to save the HTML report.

        Returns:
            Path to the saved report.
        """
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(output_path))

        logger.info("drift_report_saved", path=str(output_path))
        return str(output_path)


def load_reference_data(path: str | Path) -> pd.DataFrame:
    """Load reference data from CSV."""
    df = pd.read_csv(path)
    logger.info("reference_data_loaded", path=str(path), shape=df.shape)
    return df


if __name__ == "__main__":
    from src.common.logger import setup_logging

    setup_logging(log_level="INFO", json_format=False)

    # Demo drift detection
    ref_path = Path(__file__).parent.parent / "models" / "artifacts" / "reference_data.csv"
    if ref_path.exists():
        ref_data = load_reference_data(ref_path)
        detector = DriftDetector(reference_data=ref_data)

        # Simulate current data with slight drift
        import numpy as np

        current = ref_data.copy()
        numeric_cols = current.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:2]:
            current[col] = current[col] + np.random.normal(0, 0.5, len(current))

        result = detector.detect_drift(current, model_name="demo")
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"Reference data not found at {ref_path}")
        print("Run `python -m src.models.train` first to generate reference data.")
