"""
MLOps Sentinel — Model Management Routes.

Endpoints for listing models, versions, and promoting models.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException

from src.api.schemas.model import (
    ModelInfo,
    ModelListResponse,
    ModelPromoteRequest,
    ModelPromoteResponse,
    ModelVersionInfo,
)
from src.common.constants import API_V1_PREFIX
from src.common.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix=f"{API_V1_PREFIX}/models", tags=["Models"])


@router.get("", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List all registered models."""
    from src.db import get_db
    from src.api.services.model_service import ModelService

    db = get_db()
    async with db.session() as session:
        svc = ModelService(session)
        models = await svc.list_models()

    model_infos = [
        ModelInfo(
            id=m.id,
            name=m.name,
            version=m.version,
            mlflow_run_id=m.mlflow_run_id,
            mlflow_model_uri=m.mlflow_model_uri,
            status=m.status,
            metadata=m.metadata_,
            created_at=m.created_at,
            updated_at=m.updated_at,
        )
        for m in models
    ]

    return ModelListResponse(models=model_infos, total=len(model_infos))


@router.get("/{model_id}", response_model=ModelInfo)
async def get_model(model_id: uuid.UUID) -> ModelInfo:
    """Get a specific model by ID."""
    from src.db import get_db
    from src.api.services.model_service import ModelService

    db = get_db()
    async with db.session() as session:
        svc = ModelService(session)
        model = await svc.get_model(model_id)

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    return ModelInfo(
        id=model.id,
        name=model.name,
        version=model.version,
        mlflow_run_id=model.mlflow_run_id,
        mlflow_model_uri=model.mlflow_model_uri,
        status=model.status,
        metadata=model.metadata_,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


@router.get("/{model_name}/versions", response_model=list[ModelVersionInfo])
async def get_model_versions(model_name: str) -> list[ModelVersionInfo]:
    """Get all versions of a model."""
    from src.db import get_db
    from src.api.services.model_service import ModelService

    db = get_db()
    async with db.session() as session:
        svc = ModelService(session)
        versions = await svc.get_model_versions(model_name)

    return [
        ModelVersionInfo(
            version=v.version,
            status=v.status,
            mlflow_run_id=v.mlflow_run_id,
            created_at=v.created_at,
        )
        for v in versions
    ]


@router.post("/{model_name}/promote", response_model=ModelPromoteResponse)
async def promote_model(
    model_name: str,
    request: ModelPromoteRequest,
) -> ModelPromoteResponse:
    """Promote a model version to production."""
    from src.db import get_db
    from src.api.services.model_service import ModelService

    db = get_db()
    async with db.session() as session:
        svc = ModelService(session)
        try:
            result = await svc.promote_model(
                name=model_name,
                version=request.version,
                archive_current=request.archive_current,
            )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    return ModelPromoteResponse(**result)
