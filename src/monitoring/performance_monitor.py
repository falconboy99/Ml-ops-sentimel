"""
MLOps Sentinel — Performance Degradation Monitor.

Compares current model performance against baseline metrics
to detect degradation over configurable time windows.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.common.constants import DEFAULT_PERFORMANCE_DEGRADATION_THRESHOLD, MetricName
from src.common.logger import get_logger
from src.common.metrics import MODEL_PERFORMANCE, PERFORMANCE_DEGRADATION

logger = get_logger(__name__)


class PerformanceMonitor:
    """Monitors model performance degradation over time.

    Compares current predictions (where ground truth is available)
    against baseline metrics recorded at model registration time.
    """

    def __init__(
        self,
        baseline_metrics: dict[str, float],
        degradation_threshold: float = DEFAULT_PERFORMANCE_DEGRADATION_THRESHOLD,
    ) -> None:
        """Initialize the performance monitor.

        Args:
            baseline_metrics: Baseline metrics from model training/evaluation.
            degradation_threshold: Maximum allowed degradation percentage (0-1).
        """
        self.baseline_metrics = baseline_metrics
        self.degradation_threshold = degradation_threshold

    def check_performance(
        self,
        predictions: pd.Series | np.ndarray,
        ground_truth: pd.Series | np.ndarray,
        model_name: str = "unknown",
    ) -> dict[str, Any]:
        """Check model performance against baseline.

        Args:
            predictions: Model predictions.
            ground_truth: Actual labels.
            model_name: Model name for Prometheus labels.

        Returns:
            Dict with per-metric performance and degradation analysis.
        """
        if len(predictions) == 0 or len(ground_truth) == 0:
            return {
                "is_degraded": False,
                "message": "Insufficient data for performance evaluation",
                "metrics": {},
                "sample_size": 0,
            }

        # Calculate current metrics
        current_metrics = self._compute_metrics(predictions, ground_truth)

        # Compare with baseline
        metric_results = {}
        is_degraded = False

        for metric_name, current_value in current_metrics.items():
            baseline_value = self.baseline_metrics.get(metric_name)
            if baseline_value is None:
                continue

            degradation_pct = (baseline_value - current_value) / baseline_value if baseline_value > 0 else 0
            metric_degraded = degradation_pct > self.degradation_threshold

            metric_results[metric_name] = {
                "current_value": round(current_value, 4),
                "baseline_value": round(baseline_value, 4),
                "degradation_pct": round(degradation_pct, 4),
                "is_degraded": metric_degraded,
                "threshold": self.degradation_threshold,
            }

            if metric_degraded:
                is_degraded = True

            # Update Prometheus
            MODEL_PERFORMANCE.labels(
                model_name=model_name, metric_name=metric_name
            ).set(current_value)
            PERFORMANCE_DEGRADATION.labels(
                model_name=model_name, metric_name=metric_name
            ).set(degradation_pct)

        result = {
            "is_degraded": is_degraded,
            "metrics": metric_results,
            "sample_size": len(predictions),
            "degradation_threshold": self.degradation_threshold,
        }

        logger.info(
            "performance_check_complete",
            is_degraded=is_degraded,
            sample_size=len(predictions),
            metrics={k: v["current_value"] for k, v in metric_results.items()},
        )

        return result

    def _compute_metrics(
        self,
        predictions: pd.Series | np.ndarray,
        ground_truth: pd.Series | np.ndarray,
    ) -> dict[str, float]:
        """Compute standard classification metrics."""
        metrics = {}

        try:
            metrics["accuracy"] = float(accuracy_score(ground_truth, predictions))
        except Exception:
            pass

        try:
            metrics["precision_macro"] = float(
                precision_score(ground_truth, predictions, average="macro", zero_division=0)
            )
        except Exception:
            pass

        try:
            metrics["recall_macro"] = float(
                recall_score(ground_truth, predictions, average="macro", zero_division=0)
            )
        except Exception:
            pass

        try:
            metrics["f1_macro"] = float(
                f1_score(ground_truth, predictions, average="macro", zero_division=0)
            )
        except Exception:
            pass

        return metrics
