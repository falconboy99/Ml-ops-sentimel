"""
MLOps Sentinel — Model Schemas.

Pydantic models for model management endpoints.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Model information response."""

    id: uuid.UUID
    name: str
    version: str
    mlflow_run_id: str | None = None
    mlflow_model_uri: str | None = None
    status: str
    metadata: dict | None = None
    created_at: datetime
    updated_at: datetime


class ModelVersionInfo(BaseModel):
    """Model version details."""

    version: str
    status: str
    mlflow_run_id: str | None = None
    created_at: datetime
    metrics: dict | None = None


class ModelListResponse(BaseModel):
    """List of models response."""

    models: list[ModelInfo]
    total: int


class ModelPromoteRequest(BaseModel):
    """Request to promote a model to production."""

    version: str = Field(..., description="Version to promote")
    archive_current: bool = Field(
        default=True,
        description="Archive the current production model",
    )


class ModelPromoteResponse(BaseModel):
    """Model promotion response."""

    model_name: str
    promoted_version: str
    previous_version: str | None = None
    status: str
