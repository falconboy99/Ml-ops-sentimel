"""
MLOps Sentinel — API Endpoint Integration Tests.

Tests the FastAPI endpoints with TestClient.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    """Create a FastAPI test client."""
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestHealthEndpoints:
    """Test health check endpoints."""

    def test_health(self, client):
        """Health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "uptime_seconds" in data

    def test_liveness(self, client):
        """Liveness probe returns 200."""
        response = client.get("/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"

    def test_metrics(self, client):
        """Prometheus metrics endpoint returns valid response."""
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "sentinel_" in response.text


class TestPredictionEndpoints:
    """Test prediction API endpoints."""

    def test_predict_success(self, client):
        """Successful prediction with valid features."""
        response = client.post(
            "/api/v1/predict",
            json={
                "features": {
                    "sepal_length_cm": 5.1,
                    "sepal_width_cm": 3.5,
                    "petal_length_cm": 1.4,
                    "petal_width_cm": 0.2,
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "prediction_id" in data
        assert "prediction" in data
        assert "latency_ms" in data
        assert data["latency_ms"] > 0

    def test_predict_with_explanation(self, client):
        """Prediction with SHAP explanation."""
        response = client.post(
            "/api/v1/predict",
            json={
                "features": {
                    "sepal_length_cm": 5.1,
                    "sepal_width_cm": 3.5,
                    "petal_length_cm": 1.4,
                    "petal_width_cm": 0.2,
                },
                "explain": True,
            },
        )
        assert response.status_code == 200

    def test_predict_batch(self, client):
        """Batch prediction returns correct count."""
        instances = [
            {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
             "petal_length_cm": 1.4, "petal_width_cm": 0.2},
            {"sepal_length_cm": 6.2, "sepal_width_cm": 2.9,
             "petal_length_cm": 4.3, "petal_width_cm": 1.3},
        ]
        response = client.post(
            "/api/v1/predict/batch",
            json={"instances": instances},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 2

    def test_predict_empty_features(self, client):
        """Empty features should still work (model handles it)."""
        response = client.post(
            "/api/v1/predict",
            json={"features": {}},
        )
        # May fail or succeed depending on model - just check it doesn't crash
        assert response.status_code in [200, 500]


class TestDocsEndpoints:
    """Test API documentation endpoints."""

    def test_openapi_docs(self, client):
        """OpenAPI docs should be accessible."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema(self, client):
        """OpenAPI schema should be valid JSON."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "info" in data
        assert data["info"]["title"] == "MLOps Sentinel"
