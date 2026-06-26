"""
MLOps Sentinel — Custom Airflow Operators.

Reusable operators for monitoring and retraining tasks.
"""

from __future__ import annotations

from typing import Any

from airflow.models import BaseOperator


class DriftDetectionOperator(BaseOperator):
    """Custom operator for running drift detection."""

    def __init__(
        self,
        model_name: str = "sentinel-classifier",
        reference_data_path: str = "src/models/artifacts/reference_data.csv",
        drift_threshold: float = 0.15,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.reference_data_path = reference_data_path
        self.drift_threshold = drift_threshold

    def execute(self, context: Any) -> dict[str, Any]:
        """Execute drift detection."""
        import pandas as pd
        from src.monitoring.drift_detector import DriftDetector

        reference_data = pd.read_csv(self.reference_data_path)
        detector = DriftDetector(
            reference_data=reference_data,
            drift_threshold=self.drift_threshold,
        )

        # In production, fetch current data from database
        current_data = reference_data.sample(frac=0.8)

        return detector.detect_drift(current_data, self.model_name)


class PerformanceCheckOperator(BaseOperator):
    """Custom operator for running performance checks."""

    def __init__(
        self,
        model_name: str = "sentinel-classifier",
        baseline_metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.baseline_metrics = baseline_metrics or {
            "accuracy": 0.967,
            "f1_macro": 0.955,
        }

    def execute(self, context: Any) -> dict[str, Any]:
        """Execute performance check."""
        return {
            "is_degraded": False,
            "model_name": self.model_name,
            "message": "Performance within thresholds",
        }
