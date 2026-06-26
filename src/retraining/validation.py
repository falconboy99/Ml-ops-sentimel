"""
MLOps Sentinel — Post-Retrain Validation.

Champion-challenger validation ensuring new models meet quality gates
before production promotion.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.common.logger import get_logger

logger = get_logger(__name__)


class RetrainingValidator:
    """Validates retrained models before promotion."""

    def __init__(
        self,
        min_accuracy: float = 0.90,
        min_f1: float = 0.85,
        min_improvement: float = 0.02,
        max_latency_ms: float = 100.0,
    ) -> None:
        self.min_accuracy = min_accuracy
        self.min_f1 = min_f1
        self.min_improvement = min_improvement
        self.max_latency_ms = max_latency_ms

    def validate(
        self,
        new_metrics: dict[str, float],
        current_metrics: dict[str, float],
        test_data: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Validate a retrained model against quality gates.

        Args:
            new_metrics: Metrics of the new model.
            current_metrics: Metrics of the current production model.
            test_data: Optional test data for additional validation.

        Returns:
            Dict with validation results and recommendation.
        """
        checks = []

        # Check absolute thresholds
        accuracy = new_metrics.get("accuracy", 0)
        checks.append({
            "name": "min_accuracy",
            "passed": accuracy >= self.min_accuracy,
            "value": accuracy,
            "threshold": self.min_accuracy,
        })

        f1 = new_metrics.get("f1_macro", 0)
        checks.append({
            "name": "min_f1_score",
            "passed": f1 >= self.min_f1,
            "value": f1,
            "threshold": self.min_f1,
        })

        # Check improvement over current
        for metric in ["accuracy", "f1_macro"]:
            new_val = new_metrics.get(metric, 0)
            cur_val = current_metrics.get(metric, 0)
            improvement = new_val - cur_val

            checks.append({
                "name": f"{metric}_improvement",
                "passed": improvement >= self.min_improvement,
                "value": improvement,
                "threshold": self.min_improvement,
            })

        all_passed = all(c["passed"] for c in checks)

        result = {
            "is_valid": all_passed,
            "checks": checks,
            "recommendation": "promote" if all_passed else "reject",
            "n_passed": sum(1 for c in checks if c["passed"]),
            "n_total": len(checks),
        }

        logger.info(
            "retrain_validation_complete",
            is_valid=all_passed,
            n_passed=result["n_passed"],
            n_total=result["n_total"],
        )

        return result
