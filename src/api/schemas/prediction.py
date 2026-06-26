"""
MLOps Sentinel — Prediction Schemas.

Pydantic models for prediction request/response validation.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Single prediction request."""

    features: dict[str, float | int | str] = Field(
        ...,
        description="Input features as key-value pairs",
        examples=[{
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }],
    )
    request_id: str | None = Field(
        default=None,
        description="Optional client-provided request ID for tracing",
    )
    explain: bool = Field(
        default=False,
        description="If true, include SHAP explanation in response",
    )


class PredictionResponse(BaseModel):
    """Single prediction response."""

    prediction_id: uuid.UUID
    request_id: str
    prediction: str | float | int
    probability: float | None = None
    probabilities: dict[str, float] | None = None
    latency_ms: float
    model_name: str
    model_version: str
    explanation: dict | None = None
    timestamp: datetime


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""

    instances: list[dict[str, float | int | str]] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of feature dictionaries",
    )
    request_id: str | None = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    request_id: str
    predictions: list[PredictionResponse]
    total_count: int
    total_latency_ms: float
    avg_latency_ms: float


class GroundTruthRequest(BaseModel):
    """Submit ground truth for a prediction."""

    ground_truth: str = Field(
        ...,
        description="Actual label/value for the prediction",
    )


class GroundTruthResponse(BaseModel):
    """Ground truth submission response."""

    prediction_id: uuid.UUID
    ground_truth: str
    updated: bool
