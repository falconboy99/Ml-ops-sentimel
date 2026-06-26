"""
MLOps Sentinel — Feature Importance Tracker.

Tracks how feature importance changes over time and detects
significant shifts in feature ranking.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.common.logger import get_logger

logger = get_logger(__name__)


class FeatureImportanceTracker:
    """Tracks and compares feature importance over time."""

    def __init__(self, baseline_importance: dict[str, float] | None = None) -> None:
        self.baseline_importance = baseline_importance or {}
        self.history: list[dict[str, float]] = []

    def update(self, current_importance: dict[str, float]) -> dict[str, Any]:
        """Record current feature importance and detect ranking shifts.

        Args:
            current_importance: Current feature importance scores.

        Returns:
            Analysis of importance changes.
        """
        self.history.append(current_importance)

        if not self.baseline_importance:
            self.baseline_importance = current_importance
            return {"status": "baseline_set", "changes": {}}

        changes = {}
        baseline_rank = self._rank_features(self.baseline_importance)
        current_rank = self._rank_features(current_importance)

        for feature in current_importance:
            if feature in self.baseline_importance:
                importance_change = (
                    current_importance[feature] - self.baseline_importance[feature]
                )
                rank_change = baseline_rank.get(feature, 0) - current_rank.get(feature, 0)

                changes[feature] = {
                    "baseline_importance": self.baseline_importance[feature],
                    "current_importance": current_importance[feature],
                    "importance_change": round(importance_change, 4),
                    "baseline_rank": baseline_rank.get(feature, -1),
                    "current_rank": current_rank.get(feature, -1),
                    "rank_change": rank_change,
                }

        significant_shifts = {
            k: v for k, v in changes.items()
            if abs(v["rank_change"]) >= 2 or abs(v["importance_change"]) > 0.1
        }

        logger.info(
            "feature_importance_tracked",
            n_features=len(changes),
            n_significant_shifts=len(significant_shifts),
        )

        return {
            "status": "tracked",
            "changes": changes,
            "significant_shifts": significant_shifts,
            "has_significant_shifts": len(significant_shifts) > 0,
        }

    @staticmethod
    def _rank_features(importance: dict[str, float]) -> dict[str, int]:
        """Rank features by importance (1 = most important)."""
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        return {name: rank + 1 for rank, (name, _) in enumerate(sorted_features)}
