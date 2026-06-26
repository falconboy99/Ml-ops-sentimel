"""
MLOps Sentinel — Model Registry Wrapper.

High-level interface to MLflow Model Registry for version management.
"""

from __future__ import annotations

from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from src.common.logger import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """Wrapper around MLflow Model Registry."""

    def __init__(self, tracking_uri: str = "http://localhost:5000") -> None:
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri)

    def list_registered_models(self) -> list[dict[str, Any]]:
        """List all registered models."""
        models = self.client.search_registered_models()
        return [
            {
                "name": m.name,
                "description": m.description,
                "latest_versions": [
                    {
                        "version": v.version,
                        "stage": v.current_stage,
                        "run_id": v.run_id,
                        "status": v.status,
                    }
                    for v in (m.latest_versions or [])
                ],
            }
            for m in models
        ]

    def get_model_versions(self, name: str) -> list[dict[str, Any]]:
        """Get all versions of a registered model."""
        versions = self.client.search_model_versions(f"name='{name}'")
        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "status": v.status,
                "creation_timestamp": v.creation_timestamp,
                "description": v.description,
            }
            for v in versions
        ]

    def get_production_model_uri(self, name: str) -> str | None:
        """Get the URI of the production model."""
        versions = self.client.get_latest_versions(name, stages=["Production"])
        if versions:
            return f"models:/{name}/Production"
        return None

    def promote_to_production(self, name: str, version: str) -> dict[str, str]:
        """Promote a model version to Production stage.

        Archives the current production version first.
        """
        # Archive current production versions
        current_prod = self.client.get_latest_versions(name, stages=["Production"])
        for v in current_prod:
            self.client.transition_model_version_stage(
                name=name,
                version=v.version,
                stage="Archived",
            )
            logger.info(
                "model_version_archived",
                name=name,
                version=v.version,
            )

        # Promote new version
        self.client.transition_model_version_stage(
            name=name,
            version=version,
            stage="Production",
        )

        logger.info(
            "model_promoted_to_production",
            name=name,
            version=version,
        )

        return {
            "model_name": name,
            "version": version,
            "stage": "Production",
        }

    def get_run_metrics(self, run_id: str) -> dict[str, float]:
        """Get metrics from an MLflow run."""
        run = self.client.get_run(run_id)
        return run.data.metrics

    def get_run_params(self, run_id: str) -> dict[str, str]:
        """Get parameters from an MLflow run."""
        run = self.client.get_run(run_id)
        return run.data.params
