"""
MLOps Sentinel — FastAPI Application Entrypoint.

Production-grade FastAPI application with:
- Lifespan events for model preloading and DB initialization
- Prometheus metrics endpoint
- Structured logging
- All route registrations
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.requests import Request
from starlette.responses import Response

from src.api.config import get_settings
from src.api.middleware import setup_middleware
from src.api.routes.health import router as health_router
from src.api.routes.models import router as models_router
from src.api.routes.monitoring import alert_router, retrain_router, router as monitoring_router
from src.api.routes.predictions import router as predictions_router
from src.api.services.prediction_service import get_prediction_service
from src.common.logger import get_logger, setup_logging
from src.common.metrics import APP_INFO
from src.db import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown events."""
    settings = get_settings()

    # --- Startup ---
    setup_logging(log_level=settings.log_level, json_format=settings.app_env != "development")

    logger.info(
        "app_starting",
        app_name=settings.app_name,
        version=settings.app_version,
        env=settings.app_env,
    )

    # Initialize database
    db = init_db(
        async_url=settings.database_url,
        sync_url=settings.database_url_sync,
    )
    await db.initialize()

    # Set app info metric
    APP_INFO.info({
        "version": settings.app_version,
        "environment": settings.app_env,
    })

    # Load ML model
    prediction_service = get_prediction_service()
    prediction_service.load_model()

    logger.info("app_started", model_loaded=prediction_service.is_loaded)

    yield

    # --- Shutdown ---
    logger.info("app_shutting_down")
    await db.close()
    logger.info("app_shutdown_complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "Production-Grade Real-Time ML Model Monitoring Platform. "
            "Provides model serving, drift detection, performance monitoring, "
            "SHAP explainability, and automated retraining."
        ),
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Setup middleware
    setup_middleware(app)

    # Register routes
    app.include_router(health_router)
    app.include_router(predictions_router)
    app.include_router(models_router)
    app.include_router(monitoring_router)
    app.include_router(alert_router)
    app.include_router(retrain_router)

    # Prometheus metrics endpoint
    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        """Expose Prometheus metrics."""
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_exception",
            error=str(exc),
            path=request.url.path,
            method=request.method,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app


# Application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=settings.app_debug,
        log_level=settings.log_level.lower(),
    )
