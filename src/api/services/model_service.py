"""
MLOps Sentinel — Model Service.

Wraps MLflow Model Registry for model management operations.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.common.logger import get_logger
from src.db.models import MLModel

logger = get_logger(__name__)


class ModelService:
    """Service for model registry and version management."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_models(self) -> list[MLModel]:
        """List all registered models."""
        result = await self.session.execute(
            select(MLModel).order_by(MLModel.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_model(self, model_id: uuid.UUID) -> MLModel | None:
        """Get a model by ID."""
        result = await self.session.execute(
            select(MLModel).where(MLModel.id == model_id)
        )
        return result.scalar_one_or_none()

    async def get_model_by_name(self, name: str) -> MLModel | None:
        """Get the production model by name."""
        result = await self.session.execute(
            select(MLModel)
            .where(MLModel.name == name, MLModel.status == "production")
            .order_by(MLModel.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_model_versions(self, name: str) -> list[MLModel]:
        """Get all versions of a model."""
        result = await self.session.execute(
            select(MLModel)
            .where(MLModel.name == name)
            .order_by(MLModel.created_at.desc())
        )
        return list(result.scalars().all())

    async def register_model(
        self,
        name: str,
        version: str,
        mlflow_run_id: str | None = None,
        mlflow_model_uri: str | None = None,
        status: str = "staging",
        metadata: dict[str, Any] | None = None,
    ) -> MLModel:
        """Register a new model version."""
        model = MLModel(
            name=name,
            version=version,
            mlflow_run_id=mlflow_run_id,
            mlflow_model_uri=mlflow_model_uri,
            status=status,
            metadata_=metadata or {},
        )
        self.session.add(model)
        await self.session.flush()
        logger.info(
            "model_registered",
            name=name,
            version=version,
            status=status,
        )
        return model

    async def promote_model(
        self,
        name: str,
        version: str,
        archive_current: bool = True,
    ) -> dict[str, Any]:
        """Promote a model version to production.

        Optionally archives the current production version.
        """
        previous_version = None

        if archive_current:
            # Archive current production model
            result = await self.session.execute(
                select(MLModel).where(
                    MLModel.name == name,
                    MLModel.status == "production",
                )
            )
            current_prod = result.scalar_one_or_none()
            if current_prod:
                previous_version = current_prod.version
                current_prod.status = "archived"
                logger.info(
                    "model_archived",
                    name=name,
                    version=previous_version,
                )

        # Promote the new version
        result = await self.session.execute(
            select(MLModel).where(
                MLModel.name == name,
                MLModel.version == version,
            )
        )
        model = result.scalar_one_or_none()
        if not model:
            raise ValueError(f"Model {name} version {version} not found")

        model.status = "production"
        await self.session.flush()

        logger.info(
            "model_promoted",
            name=name,
            version=version,
            previous_version=previous_version,
        )

        return {
            "model_name": name,
            "promoted_version": version,
            "previous_version": previous_version,
            "status": "production",
        }
