"""
MLOps Sentinel — Concept Drift Monitor.

Monitors for concept drift (changes in the relationship between
features and target) and prediction distribution drift using
Evidently AI TargetDriftPreset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import TargetDriftPreset
from evidently.report import Report

from src.common.constants import DriftType
from src.common.logger import get_logger
from src.common.metrics import DRIFT_CHECKS_TOTAL, DRIFT_DETECTED, DRIFT_SCORE

logger = get_logger(__name__)


class ConceptDriftMonitor:
    """Monitors for concept drift and prediction distribution shift.

    Concept drift occurs when the relationship between features and the
    target variable changes, even if the feature distributions remain stable.
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        target_column: str = "target",
        prediction_column: str = "prediction",
    ) -> None:
        self.reference_data = reference_data
        self.target_column = target_column
        self.prediction_column = prediction_column

    def detect_concept_drift(
        self,
        current_data: pd.DataFrame,
        model_name: str = "unknown",
    ) -> dict[str, Any]:
        """Detect concept drift by analyzing target/prediction distribution shift.

        Args:
            current_data: Recent production data with predictions and ground truth.
            model_name: Model name for Prometheus labels.

        Returns:
            Dict with concept drift analysis results.
        """
        if current_data.empty:
            return {
                "is_drifted": False,
                "drift_score": 0.0,
                "drift_type": DriftType.CONCEPT,
                "message": "No data available",
            }

        column_mapping = ColumnMapping(
            target=self.target_column if self.target_column in current_data.columns else None,
            prediction=self.prediction_column if self.prediction_column in current_data.columns else None,
        )

        # Run target drift detection
        try:
            report = Report(metrics=[TargetDriftPreset()])
            report.run(
                reference_data=self.reference_data,
                current_data=current_data,
                column_mapping=column_mapping,
            )

            report_dict = report.as_dict()
            results = self._parse_results(report_dict)
        except Exception as e:
            logger.warning("concept_drift_detection_failed", error=str(e))
            results = self._compute_statistical_drift(current_data)

        # Update Prometheus
        DRIFT_SCORE.labels(model_name=model_name, drift_type="concept").set(
            results["drift_score"]
        )
        DRIFT_DETECTED.labels(model_name=model_name, drift_type="concept").set(
            1 if results["is_drifted"] else 0
        )
        DRIFT_CHECKS_TOTAL.labels(
            model_name=model_name,
            drift_type="concept",
            result="drifted" if results["is_drifted"] else "ok",
        ).inc()

        logger.info("concept_drift_check_complete", **{
            k: v for k, v in results.items() if k != "details"
        })

        return results

    def _parse_results(self, report_dict: dict) -> dict[str, Any]:
        """Parse Evidently target drift report."""
        metrics = report_dict.get("metrics", [])

        drift_detected = False
        drift_score = 0.0
        details = {}

        for metric in metrics:
            result = metric.get("result", {})
            if "drift_detected" in result:
                drift_detected = result.get("drift_detected", False)
                drift_score = result.get("drift_score", 0.0)
                details = {
                    "stattest_name": result.get("stattest_name"),
                    "stattest_threshold": result.get("stattest_threshold"),
                    "column_name": result.get("column_name"),
                }

        return {
            "is_drifted": drift_detected,
            "drift_score": round(float(drift_score), 4),
            "drift_type": DriftType.CONCEPT,
            "details": details,
        }

    def _compute_statistical_drift(
        self, current_data: pd.DataFrame
    ) -> dict[str, Any]:
        """Fallback: compute PSI for prediction distribution."""
        if self.prediction_column not in current_data.columns:
            return {
                "is_drifted": False,
                "drift_score": 0.0,
                "drift_type": DriftType.CONCEPT,
                "message": "No prediction column in current data",
            }

        if self.prediction_column not in self.reference_data.columns:
            return {
                "is_drifted": False,
                "drift_score": 0.0,
                "drift_type": DriftType.CONCEPT,
                "message": "No prediction column in reference data",
            }

        ref_pred = self.reference_data[self.prediction_column]
        cur_pred = current_data[self.prediction_column]

        psi = self._calculate_psi(ref_pred, cur_pred)

        return {
            "is_drifted": psi > 0.2,
            "drift_score": round(psi, 4),
            "drift_type": DriftType.CONCEPT,
            "details": {"method": "psi", "threshold": 0.2},
        }

    @staticmethod
    def _calculate_psi(
        reference: pd.Series,
        current: pd.Series,
        n_bins: int = 10,
    ) -> float:
        """Calculate Population Stability Index (PSI).

        PSI < 0.1: No significant change
        0.1 <= PSI < 0.2: Moderate change
        PSI >= 0.2: Significant change (drift)
        """
        eps = 1e-6

        # Create bins from reference distribution
        breakpoints = np.linspace(
            min(reference.min(), current.min()),
            max(reference.max(), current.max()),
            n_bins + 1,
        )

        ref_counts = np.histogram(reference, bins=breakpoints)[0]
        cur_counts = np.histogram(current, bins=breakpoints)[0]

        ref_pct = ref_counts / len(reference) + eps
        cur_pct = cur_counts / len(current) + eps

        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi)
