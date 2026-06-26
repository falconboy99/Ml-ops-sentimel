"""
MLOps Sentinel — SHAP Explainer Unit Tests.
"""

from __future__ import annotations

import pytest

from src.explainability.shap_explainer import ShapExplainer


class TestShapExplainer:
    """Tests for SHAP explainability."""

    def test_explain_single_prediction(self, trained_model, sample_features, iris_data):
        """Test SHAP explanation for a single prediction."""
        _, _, feature_names = iris_data
        explainer = ShapExplainer()

        result = explainer.explain_prediction(
            trained_model, sample_features, feature_names
        )

        assert "shap_values" in result
        assert "feature_importance" in result
        assert "base_value" in result
        assert "top_features" in result
        assert len(result["shap_values"]) == 4  # 4 features
        assert len(result["top_features"]) <= 5

    def test_feature_importance_is_sorted(self, trained_model, sample_features, iris_data):
        """Feature importance should be sorted descending."""
        _, _, feature_names = iris_data
        explainer = ShapExplainer()

        result = explainer.explain_prediction(
            trained_model, sample_features, feature_names
        )

        importance_values = list(result["feature_importance"].values())
        assert importance_values == sorted(importance_values, reverse=True)

    def test_batch_explanation(self, trained_model, iris_data):
        """Test batch SHAP explanation."""
        X, _, _ = iris_data
        explainer = ShapExplainer()

        result = explainer.explain_batch(trained_model, X.head(10))

        assert "global_feature_importance" in result
        assert result["n_samples"] == 10
        assert len(result["global_feature_importance"]) == 4

    def test_base_value_is_float(self, trained_model, sample_features, iris_data):
        """Base value should be a float."""
        _, _, feature_names = iris_data
        explainer = ShapExplainer()

        result = explainer.explain_prediction(
            trained_model, sample_features, feature_names
        )

        assert isinstance(result["base_value"], float)
