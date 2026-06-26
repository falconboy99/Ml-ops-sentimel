"""
MLOps Sentinel — Monitoring Schemas.

Pydantic models for monitoring and alerting endpoints.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class DriftReportResponse(BaseModel):
    """Drift report response."""

    id: uuid.UUID
    model_id: uuid.UUID
    drift_type: str
    drift_score: float
    is_drifted: bool
    feature_drift_details: dict | None = None
    sample_size: int
    window_start: datetime
    window_end: datetime
    created_at: datetime


class PerformanceMetricResponse(BaseModel):
    """Performance metric response."""

    id: uuid.UUID
    model_id: uuid.UUID
    metric_name: str
    metric_value: float
    baseline_value: float
    degradation_pct: float
    is_degraded: bool
    sample_size: int
    window_start: datetime
    window_end: datetime
    created_at: datetime


class MonitoringCheckRequest(BaseModel):
    """Request to trigger an ad-hoc monitoring check."""

    model_id: uuid.UUID | None = None
    check_types: list[str] = Field(
        default=["data_drift", "performance"],
        description="Types of checks to run: data_drift, concept_drift, performance, data_quality",
    )
    window_hours: int = Field(default=24, ge=1, le=720)


class MonitoringCheckResponse(BaseModel):
    """Monitoring check result."""

    model_name: str
    checks_performed: list[str]
    drift_detected: bool
    performance_degraded: bool
    alerts_triggered: int
    details: dict


class AlertResponse(BaseModel):
    """Alert response."""

    id: uuid.UUID
    model_id: uuid.UUID
    alert_type: str
    severity: str
    channel: str
    status: str
    message: str
    details: dict | None = None
    triggered_at: datetime
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None


class AlertListResponse(BaseModel):
    """Paginated alert list."""

    alerts: list[AlertResponse]
    total: int
    page: int
    page_size: int


class RetrainingStatusResponse(BaseModel):
    """Retraining job status."""

    id: uuid.UUID
    model_id: uuid.UUID
    trigger_reason: str
    status: str
    old_metrics: dict | None = None
    new_metrics: dict | None = None
    new_model_version: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str
    uptime_seconds: float
    database: str = "connected"
    mlflow: str = "connected"
    model_loaded: bool = True
    active_model: str | None = None
    active_model_version: str | None = None
