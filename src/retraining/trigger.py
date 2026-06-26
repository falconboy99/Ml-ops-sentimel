"""
MLOps Sentinel — Retraining Trigger.

Decision engine that evaluates drift scores and performance metrics
to determine if automated retraining should be initiated.
"""

from __future__ import annotations

from typing import Any

from src.common.constants import RetrainingTrigger
from src.common.logger import get_logger

logger = get_logger(__name__)


class RetrainingTriggerEngine:
    """Evaluates conditions to decide if retraining is needed."""

    def __init__(
        self,
        drift_threshold: float = 0.15,
        performance_threshold: float = 0.05,
        min_samples: int = 100,
        auto_retrain: bool = True,
    ) -> None:
        self.drift_threshold = drift_threshold
        self.performance_threshold = performance_threshold
        self.min_samples = min_samples
        self.auto_retrain = auto_retrain

    def should_retrain(
        self,
        drift_results: dict[str, Any] | None = None,
        performance_results: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether retraining should be triggered.

        Args:
            drift_results: Latest drift detection results.
            performance_results: Latest performance check results.

        Returns:
            Dict with decision, trigger reason, and confidence.
        """
        reasons = []
        confidence = 0.0

        # Check drift
        if drift_results and drift_results.get("is_drifted"):
            drift_score = drift_results.get("drift_score", 0)
            reasons.append(RetrainingTrigger.DRIFT)
            confidence = max(confidence, min(drift_score / self.drift_threshold, 1.0))

        # Check performance
        if performance_results and performance_results.get("is_degraded"):
            reasons.append(RetrainingTrigger.PERFORMANCE)
            # Get worst degradation
            for metric_name, metric_data in performance_results.get("metrics", {}).items():
                if metric_data.get("is_degraded"):
                    degradation = metric_data.get("degradation_pct", 0)
                    confidence = max(confidence, min(degradation / self.performance_threshold, 1.0))

        should_retrain = len(reasons) > 0 and self.auto_retrain

        decision = {
            "should_retrain": should_retrain,
            "trigger_reasons": [r.value if hasattr(r, "value") else r for r in reasons],
            "confidence": round(confidence, 4),
            "auto_retrain_enabled": self.auto_retrain,
        }

        logger.info("retraining_decision", **decision)
        return decision
