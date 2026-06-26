"""
MLOps Sentinel — Dashboard API Client.

HTTP client for communicating with the FastAPI backend.
"""

from __future__ import annotations

from typing import Any

import httpx
import streamlit as st


class SentinelAPIClient:
    """HTTP client for the MLOps Sentinel API."""

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self.base_url = base_url.rstrip("/")

    def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        """GET request to the API."""
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(f"{self.base_url}{path}", params=params)
                response.raise_for_status()
                return response.json()
        except Exception as e:
            return {"error": str(e)}

    def _post(self, path: str, json: dict | None = None) -> dict[str, Any]:
        """POST request to the API."""
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(f"{self.base_url}{path}", json=json)
                response.raise_for_status()
                return response.json()
        except Exception as e:
            return {"error": str(e)}

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def predict(self, features: dict) -> dict[str, Any]:
        return self._post("/api/v1/predict", json={"features": features})

    def list_models(self) -> dict[str, Any]:
        return self._get("/api/v1/models")

    def get_drift_reports(self, limit: int = 20) -> list[dict]:
        result = self._get("/api/v1/monitoring/drift", params={"limit": limit})
        return result if isinstance(result, list) else []

    def get_performance_metrics(self, model_id: str) -> list[dict]:
        result = self._get(
            "/api/v1/monitoring/performance",
            params={"model_id": model_id},
        )
        return result if isinstance(result, list) else []

    def get_alerts(self, page: int = 1, page_size: int = 20) -> dict[str, Any]:
        return self._get(
            "/api/v1/alerts",
            params={"page": page, "page_size": page_size},
        )

    def acknowledge_alert(self, alert_id: str) -> dict[str, Any]:
        return self._post(f"/api/v1/alerts/{alert_id}/acknowledge")

    def trigger_retraining(self, reason: str = "manual") -> dict[str, Any]:
        return self._post("/api/v1/retrain/trigger", json={"reason": reason})


@st.cache_resource
def get_api_client() -> SentinelAPIClient:
    """Get cached API client."""
    base_url = st.session_state.get("api_url", "http://localhost:8000")
    return SentinelAPIClient(base_url)
