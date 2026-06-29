"""
MLOps Sentinel — API Middleware.

Request logging, CORS, API key auth, and Prometheus metrics middleware.
"""

from __future__ import annotations

import secrets
import time
import uuid

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.api.config import get_settings
from src.common.metrics import REQUEST_COUNT, REQUEST_LATENCY


def setup_middleware(app: FastAPI) -> None:
    """Configure all middleware for the FastAPI application."""
    settings = get_settings()

    # CORS — never combine a wildcard origin with credentials. Origins are
    # explicitly allow-listed via configuration (CWE-942 / CWE-346).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )

    # Request logging & metrics
    app.add_middleware(RequestLoggingMiddleware)

    # API Key auth (skip for health endpoints)
    if not settings.app_debug:
        app.add_middleware(APIKeyMiddleware)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs every request with structured context and records Prometheus metrics."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))

        # Bind request ID to structlog context
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        start_time = time.perf_counter()

        response = await call_next(request)

        elapsed = time.perf_counter() - start_time
        status_code = response.status_code

        # Set response headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{elapsed:.4f}s"

        # Record Prometheus metrics
        endpoint = request.url.path
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()
        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(elapsed)

        # Log request completion
        logger = structlog.get_logger("api.request")
        log_method = logger.info if status_code < 400 else logger.warning
        log_method(
            "request_completed",
            status_code=status_code,
            duration_ms=round(elapsed * 1000, 2),
            client_ip=request.client.host if request.client else None,
        )

        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Simple API key authentication middleware.

    Skips auth for health endpoints and metrics.
    """

    SKIP_PATHS = {"/health", "/ready", "/live", "/metrics"}

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if request.url.path in self.SKIP_PATHS:
            return await call_next(request)

        settings = get_settings()
        api_key = request.headers.get("X-API-Key")

        # Constant-time comparison to avoid leaking the key via timing (CWE-208).
        if not api_key or not secrets.compare_digest(api_key, settings.api_key):
            return Response(
                content='{"detail": "Invalid or missing API key"}',
                status_code=401,
                media_type="application/json",
            )

        return await call_next(request)
