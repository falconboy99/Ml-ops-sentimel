"""
MLOps Sentinel — SHAP Explainer.

Provides per-prediction and global SHAP explanations for model interpretability.
Supports TreeExplainer for tree-based models and KernelExplainer as fallback.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.common.logger import get_logger

logger = get_logger(__name__)


class ShapExplainer:
    """Wraps SHAP for model-agnostic explanations."""

    def __init__(self) -> None:
        self._explainer_cache: dict[str, Any] = {}

    def explain_prediction(
        self,
        model: Any,
        features: dict[str, float | int | str],
        feature_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate SHAP explanation for a single prediction.

        Args:
            model: Trained model (sklearn-compatible).
            features: Input features as key-value pairs.
            feature_names: Feature names for labeling.

        Returns:
            Dict with SHAP values, feature importance, and base value.
        """
        try:
            # Prepare input
            if feature_names:
                X = pd.DataFrame([{name: features.get(name, 0) for name in feature_names}])
            else:
                X = pd.DataFrame([features])

            # Get or create explainer
            explainer = self._get_explainer(model, X)
            shap_values = explainer.shap_values(X)

            # Handle multi-class: shap_values is a list of arrays
            if isinstance(shap_values, list):
                # Use the class with highest prediction
                prediction = model.predict(X)[0]
                if isinstance(prediction, (int, np.integer)):
                    class_idx = int(prediction)
                else:
                    class_idx = 0
                values = shap_values[class_idx][0]
                base_value = (
                    explainer.expected_value[class_idx]
                    if isinstance(explainer.expected_value, (list, np.ndarray))
                    else explainer.expected_value
                )
            else:
                values = shap_values[0]
                base_value = (
                    explainer.expected_value
                    if not isinstance(explainer.expected_value, (list, np.ndarray))
                    else explainer.expected_value[0]
                )

            # Build feature importance
            col_names = list(X.columns)
            importance = {}
            shap_dict = {}

            for i, col in enumerate(col_names):
                val = float(values[i])
                shap_dict[col] = val
                importance[col] = abs(val)

            # Sort by importance
            importance = dict(
                sorted(importance.items(), key=lambda x: x[1], reverse=True)
            )

            return {
                "shap_values": shap_dict,
                "feature_importance": importance,
                "base_value": float(base_value),
                "top_features": list(importance.keys())[:5],
            }

        except Exception as e:
            logger.error("shap_explanation_failed", error=str(e))
            return {
                "error": str(e),
                "shap_values": {},
                "feature_importance": {},
                "base_value": 0.0,
            }

    def explain_batch(
        self,
        model: Any,
        data: pd.DataFrame,
    ) -> dict[str, Any]:
        """Generate SHAP explanations for a batch of predictions.

        Returns global feature importance across all samples.
        """
        try:
            explainer = self._get_explainer(model, data)
            shap_values = explainer.shap_values(data)

            if isinstance(shap_values, list):
                # Multi-class: average absolute SHAP values across classes
                mean_abs_shap = np.mean(
                    [np.abs(sv).mean(axis=0) for sv in shap_values], axis=0
                )
            else:
                mean_abs_shap = np.abs(shap_values).mean(axis=0)

            feature_importance = dict(
                zip(
                    data.columns,
                    [float(v) for v in mean_abs_shap],
                )
            )
            feature_importance = dict(
                sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            )

            return {
                "global_feature_importance": feature_importance,
                "n_samples": len(data),
            }

        except Exception as e:
            logger.error("shap_batch_explanation_failed", error=str(e))
            return {"error": str(e), "global_feature_importance": {}}

    def _get_explainer(self, model: Any, X: pd.DataFrame) -> Any:
        """Get the appropriate SHAP explainer for the model type."""
        model_id = id(model)

        if model_id not in self._explainer_cache:
            try:
                # Try TreeExplainer first (fastest for tree-based models)
                explainer = shap.TreeExplainer(model)
                logger.debug("using_tree_explainer")
            except Exception:
                try:
                    # Fall back to KernelExplainer
                    background = shap.sample(X, min(100, len(X)))
                    explainer = shap.KernelExplainer(model.predict_proba, background)
                    logger.debug("using_kernel_explainer")
                except Exception:
                    # Last resort: use predict instead of predict_proba
                    background = shap.sample(X, min(100, len(X)))
                    explainer = shap.KernelExplainer(model.predict, background)
                    logger.debug("using_kernel_explainer_predict")

            self._explainer_cache[model_id] = explainer

        return self._explainer_cache[model_id]
