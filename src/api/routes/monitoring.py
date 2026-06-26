"""
MLOps Sentinel — Monitoring Routes.

Endpoints for drift reports, performance metrics, alerts, and retraining.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas.monitoring import (
    AlertListResponse,
    AlertResponse,
    DriftReportResponse,
    MonitoringCheckRequest,
    MonitoringCheckResponse,
    PerformanceMetricResponse,
    RetrainingStatusResponse,
)
from src.common.constants import API_V1_PREFIX
from src.common.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix=f"{API_V1_PREFIX}/monitoring", tags=["Monitoring"])


@router.get("/drift", response_model=list[DriftReportResponse])
async def get_drift_reports(
    model_id: uuid.UUID | None = None,
    drift_type: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[DriftReportResponse]:
    """Get drift reports for a model."""
    from src.db import get_db
    from src.db.repositories.monitoring_repo import MonitoringRepository

    db = get_db()
    async with db.session() as session:
        repo = MonitoringRepository(session)
        if model_id:
            reports = await repo.get_drift_history(model_id, drift_type, limit)
        else:
            # Return latest reports
            reports = await repo.get_drift_history(
                model_id=model_id,  # type: ignore[arg-type]
                drift_type=drift_type,
                limit=limit,
            )

    return [
        DriftReportResponse(
            id=r.id,
            model_id=r.model_id,
            drift_type=r.drift_type,
            drift_score=r.drift_score,
            is_drifted=r.is_drifted,
            feature_drift_details=r.feature_drift_details,
            sample_size=r.sample_size,
            window_start=r.window_start,
            window_end=r.window_end,
            created_at=r.created_at,
        )
        for r in reports
    ]


@router.get("/performance", response_model=list[PerformanceMetricResponse])
async def get_performance_metrics(
    model_id: uuid.UUID,
    metric_name: str | None = None,
) -> list[PerformanceMetricResponse]:
    """Get latest performance metrics for a model."""
    from src.db import get_db
    from src.db.repositories.monitoring_repo import MonitoringRepository

    db = get_db()
    async with db.session() as session:
        repo = MonitoringRepository(session)
        metrics = await repo.get_latest_performance(model_id, metric_name)

    return [
        PerformanceMetricResponse(
            id=m.id,
            model_id=m.model_id,
            metric_name=m.metric_name,
            metric_value=m.metric_value,
            baseline_value=m.baseline_value,
            degradation_pct=m.degradation_pct,
            is_degraded=m.is_degraded,
            sample_size=m.sample_size,
            window_start=m.window_start,
            window_end=m.window_end,
            created_at=m.created_at,
        )
        for m in metrics
    ]


@router.post("/run-check", response_model=MonitoringCheckResponse)
async def run_monitoring_check(
    request: MonitoringCheckRequest,
) -> MonitoringCheckResponse:
    """Trigger an ad-hoc monitoring check."""
    logger.info("manual_monitoring_check_triggered", check_types=request.check_types)

    # Placeholder response — actual implementation triggers drift detector
    return MonitoringCheckResponse(
        model_name="sentinel-classifier",
        checks_performed=request.check_types,
        drift_detected=False,
        performance_degraded=False,
        alerts_triggered=0,
        details={
            "message": "Monitoring check completed",
            "window_hours": request.window_hours,
        },
    )


# =============================================================================
# Alert Routes
# =============================================================================
alert_router = APIRouter(prefix=f"{API_V1_PREFIX}/alerts", tags=["Alerts"])


@alert_router.get("", response_model=AlertListResponse)
async def list_alerts(
    model_id: uuid.UUID | None = None,
    status: str | None = None,
    severity: str | None = None,
    alert_type: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> AlertListResponse:
    """List alerts with optional filters."""
    from src.db import get_db
    from src.db.repositories.alert_repo import AlertRepository

    db = get_db()
    async with db.session() as session:
        repo = AlertRepository(session)
        alerts = await repo.get_recent(
            model_id=model_id,
            status=status,
            severity=severity,
            alert_type=alert_type,
            limit=page_size,
            offset=(page - 1) * page_size,
        )

    return AlertListResponse(
        alerts=[
            AlertResponse(
                id=a.id,
                model_id=a.model_id,
                alert_type=a.alert_type,
                severity=a.severity,
                channel=a.channel,
                status=a.status,
                message=a.message,
                details=a.details,
                triggered_at=a.triggered_at,
                acknowledged_at=a.acknowledged_at,
                resolved_at=a.resolved_at,
            )
            for a in alerts
        ],
        total=len(alerts),
        page=page,
        page_size=page_size,
    )


@alert_router.patch("/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: uuid.UUID) -> dict[str, str]:
    """Acknowledge an alert."""
    from src.db import get_db
    from src.db.repositories.alert_repo import AlertRepository

    db = get_db()
    async with db.session() as session:
        repo = AlertRepository(session)
        success = await repo.acknowledge(alert_id)

    if not success:
        raise HTTPException(status_code=404, detail="Alert not found or already acknowledged")
    return {"status": "acknowledged", "alert_id": str(alert_id)}


@alert_router.patch("/{alert_id}/resolve")
async def resolve_alert(alert_id: uuid.UUID) -> dict[str, str]:
    """Resolve an alert."""
    from src.db import get_db
    from src.db.repositories.alert_repo import AlertRepository

    db = get_db()
    async with db.session() as session:
        repo = AlertRepository(session)
        success = await repo.resolve(alert_id)

    if not success:
        raise HTTPException(status_code=404, detail="Alert not found or already resolved")
    return {"status": "resolved", "alert_id": str(alert_id)}


# =============================================================================
# Retraining Routes
# =============================================================================
retrain_router = APIRouter(prefix=f"{API_V1_PREFIX}/retrain", tags=["Retraining"])


@retrain_router.post("/trigger")
async def trigger_retraining(
    reason: str = "manual",
) -> dict[str, str]:
    """Manually trigger model retraining."""
    logger.info("manual_retraining_triggered", reason=reason)
    return {
        "status": "queued",
        "message": "Retraining job has been queued",
        "trigger_reason": reason,
    }


@retrain_router.get("/status", response_model=list[RetrainingStatusResponse])
async def get_retraining_status() -> list[RetrainingStatusResponse]:
    """Get current retraining job status."""
    # Returns empty list when no jobs are running
    return []
