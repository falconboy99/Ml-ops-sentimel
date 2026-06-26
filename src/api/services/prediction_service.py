"""
MLOps Sentinel — Prediction Service.

Core inference logic: loads model from MLflow, runs predictions,
measures latency, and triggers async logging.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.api.config import get_settings
from src.common.logger import get_logger
from src.common.metrics import PREDICTION_LATENCY, PREDICTIONS_TOTAL

logger = get_logger(__name__)


class PredictionService:
    """Handles model loading and inference."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_name: str = ""
        self.model_version: str = ""
        self.model_uri: str = ""
        self.feature_names: list[str] = []
        self._loaded = False

    def load_model(self, model_uri: str | None = None) -> None:
        """Load model from MLflow registry.

        Args:
            model_uri: MLflow model URI. If None, loads from settings.
        """
        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        if model_uri:
            self.model_uri = model_uri
        else:
            self.model_uri = f"models:/{settings.model_name}/{settings.model_stage}"

        try:
            self.model = mlflow.pyfunc.load_model(self.model_uri)
            self.model_name = settings.model_name
            self.model_version = settings.model_stage
            self._loaded = True

            # Try to get feature names from model metadata
            if hasattr(self.model, "metadata") and self.model.metadata:
                signature = self.model.metadata.signature
                if signature and signature.inputs:
                    self.feature_names = [
                        inp.name for inp in signature.inputs.inputs
                    ]

            logger.info(
                "model_loaded",
                model_uri=self.model_uri,
                model_name=self.model_name,
                feature_names=self.feature_names,
            )
        except Exception as e:
            logger.error("model_load_failed", error=str(e), model_uri=self.model_uri)
            # Load a fallback in-memory model for development
            self._load_fallback_model()

    def _load_fallback_model(self) -> None:
        """Load a simple fallback model for development/testing."""
        from sklearn.datasets import load_iris
        from sklearn.ensemble import RandomForestClassifier

        logger.warning("loading_fallback_model", reason="MLflow model unavailable")
        iris = load_iris()
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(iris.data, iris.target)

        self.model = clf
        self.model_name = "fallback-iris-classifier"
        self.model_version = "fallback"
        self.feature_names = list(iris.feature_names)
        self._loaded = True

        logger.info(
            "fallback_model_loaded",
            model_name=self.model_name,
            feature_names=self.feature_names,
        )

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded

    def predict(
        self,
        features: dict[str, float | int | str],
    ) -> dict[str, Any]:
        """Run a single prediction.

        Args:
            features: Input features as key-value pairs.

        Returns:
            Dict with prediction, probability, latency_ms.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.perf_counter()

        # Convert features to DataFrame
        df = pd.DataFrame([features])

        # Run prediction
        if hasattr(self.model, "predict"):
            # sklearn-style model
            prediction = self.model.predict(df)
            probabilities = None
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(df)
                probabilities = {
                    str(cls): float(prob)
                    for cls, prob in zip(self.model.classes_, proba[0])
                }
                max_proba = float(np.max(proba[0]))
            else:
                max_proba = None

            result_prediction = prediction[0]
            if isinstance(result_prediction, np.integer):
                result_prediction = int(result_prediction)
            elif isinstance(result_prediction, np.floating):
                result_prediction = float(result_prediction)
        else:
            # MLflow pyfunc model
            prediction = self.model.predict(df)
            result_prediction = prediction.iloc[0] if hasattr(prediction, "iloc") else prediction[0]
            probabilities = None
            max_proba = None

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Record Prometheus metrics
        PREDICTION_LATENCY.labels(
            model_name=self.model_name,
            model_version=self.model_version,
        ).observe(elapsed_ms / 1000)

        PREDICTIONS_TOTAL.labels(
            model_name=self.model_name,
            model_version=self.model_version,
            status="success",
        ).inc()

        return {
            "prediction": result_prediction,
            "probability": max_proba,
            "probabilities": probabilities,
            "latency_ms": round(elapsed_ms, 3),
        }

    def predict_batch(
        self,
        instances: list[dict[str, float | int | str]],
    ) -> list[dict[str, Any]]:
        """Run batch predictions.

        Args:
            instances: List of feature dictionaries.

        Returns:
            List of prediction result dicts.
        """
        results = []
        for features in instances:
            result = self.predict(features)
            results.append(result)
        return results

    def get_model_info(self) -> dict[str, Any]:
        """Get current model information."""
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_uri": self.model_uri,
            "feature_names": self.feature_names,
            "is_loaded": self._loaded,
        }


# Global singleton
_prediction_service: PredictionService | None = None


def get_prediction_service() -> PredictionService:
    """Get or create the global PredictionService."""
    global _prediction_service
    if _prediction_service is None:
        _prediction_service = PredictionService()
    return _prediction_service
