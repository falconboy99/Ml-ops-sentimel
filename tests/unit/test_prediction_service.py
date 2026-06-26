"""
MLOps Sentinel — Prediction Service Unit Tests.
"""

from __future__ import annotations

import pytest

from src.api.services.prediction_service import PredictionService


class TestPredictionService:
    """Tests for the prediction service."""

    def test_load_fallback_model(self):
        """Test fallback model loads when MLflow is unavailable."""
        svc = PredictionService()
        svc._load_fallback_model()

        assert svc.is_loaded
        assert svc.model_name == "fallback-iris-classifier"
        assert len(svc.feature_names) == 4

    def test_predict_single(self, sample_features):
        """Test single prediction with fallback model."""
        svc = PredictionService()
        svc._load_fallback_model()

        result = svc.predict(sample_features)

        assert "prediction" in result
        assert "probability" in result
        assert "latency_ms" in result
        assert result["latency_ms"] > 0
        assert result["prediction"] in [0, 1, 2]

    def test_predict_batch(self, sample_features):
        """Test batch prediction."""
        svc = PredictionService()
        svc._load_fallback_model()

        instances = [sample_features] * 5
        results = svc.predict_batch(instances)

        assert len(results) == 5
        for result in results:
            assert "prediction" in result
            assert "latency_ms" in result

    def test_predict_without_loading(self, sample_features):
        """Test prediction fails when model not loaded."""
        svc = PredictionService()

        with pytest.raises(RuntimeError, match="Model not loaded"):
            svc.predict(sample_features)

    def test_model_info(self):
        """Test model info retrieval."""
        svc = PredictionService()
        svc._load_fallback_model()

        info = svc.get_model_info()

        assert info["model_name"] == "fallback-iris-classifier"
        assert info["is_loaded"] is True
        assert len(info["feature_names"]) == 4

    def test_predict_with_probabilities(self, sample_features):
        """Test prediction returns probabilities."""
        svc = PredictionService()
        svc._load_fallback_model()

        result = svc.predict(sample_features)

        assert result["probabilities"] is not None
        assert len(result["probabilities"]) == 3  # 3 Iris classes
        # Probabilities should sum to ~1.0
        total = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 0.01
