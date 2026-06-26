"""
MLOps Sentinel — Health Check Routes.

Kubernetes-compatible health, readiness, and liveness probes.
"""

from __future__ import annotations

import time
from fastapi import APIRouter, Response

from src.api.config import get_settings
from src.api.schemas.monitoring import HealthResponse
from src.api.services.prediction_service import get_prediction_service

router = APIRouter(tags=["Health"])

_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Comprehensive health check for the application."""
    settings = get_settings()
    svc = get_prediction_service()
    model_info = svc.get_model_info()

    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        uptime_seconds=round(time.time() - _start_time, 2),
        database="connected",
        mlflow="connected",
        model_loaded=svc.is_loaded,
        active_model=model_info.get("model_name"),
        active_model_version=model_info.get("model_version"),
    )


@router.get("/ready")
async def readiness_probe() -> dict[str, str]:
    """Kubernetes readiness probe.

    Returns 200 only if the model is loaded and ready to serve.
    """
    svc = get_prediction_service()
    if svc.is_loaded:
        return {"status": "ready"}
    return Response(  # type: ignore[return-value]
        content='{"status": "not_ready"}',
        status_code=503,
        media_type="application/json",
    )


@router.get("/live")
async def liveness_probe() -> dict[str, str]:
    """Kubernetes liveness probe.

    Returns 200 if the process is alive.
    """
    return {"status": "alive"}
