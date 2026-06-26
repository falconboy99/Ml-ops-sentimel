"""
MLOps Sentinel — Prometheus Metrics Definitions.

Centralized metrics registry for the platform. All Prometheus metrics
are defined here to avoid duplication and ensure consistent naming.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

# =============================================================================
# Application Info
# =============================================================================
APP_INFO = Info(
    "sentinel_app",
    "MLOps Sentinel application information",
)

# =============================================================================
# Prediction Metrics
# =============================================================================
PREDICTION_LATENCY = Histogram(
    "sentinel_prediction_latency_seconds",
    "Time spent processing prediction requests",
    labelnames=["model_name", "model_version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

PREDICTIONS_TOTAL = Counter(
    "sentinel_predictions_total",
    "Total number of predictions made",
    labelnames=["model_name", "model_version", "status"],
)

PREDICTION_BATCH_SIZE = Histogram(
    "sentinel_prediction_batch_size",
    "Size of batch prediction requests",
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
)

# =============================================================================
# Drift Metrics
# =============================================================================
DRIFT_SCORE = Gauge(
    "sentinel_drift_score",
    "Current drift score for the model",
    labelnames=["model_name", "drift_type"],
)

DRIFT_DETECTED = Gauge(
    "sentinel_drift_detected",
    "Whether drift has been detected (1=yes, 0=no)",
    labelnames=["model_name", "drift_type"],
)

DRIFT_CHECKS_TOTAL = Counter(
    "sentinel_drift_checks_total",
    "Total number of drift checks performed",
    labelnames=["model_name", "drift_type", "result"],
)

# =============================================================================
# Model Performance Metrics
# =============================================================================
MODEL_PERFORMANCE = Gauge(
    "sentinel_model_performance",
    "Current model performance metric value",
    labelnames=["model_name", "metric_name"],
)

PERFORMANCE_DEGRADATION = Gauge(
    "sentinel_performance_degradation_pct",
    "Performance degradation percentage from baseline",
    labelnames=["model_name", "metric_name"],
)

# =============================================================================
# Alert Metrics
# =============================================================================
ALERTS_TRIGGERED = Counter(
    "sentinel_alerts_triggered_total",
    "Total number of alerts triggered",
    labelnames=["alert_type", "severity", "channel"],
)

ALERTS_ACTIVE = Gauge(
    "sentinel_alerts_active",
    "Number of currently active (unresolved) alerts",
    labelnames=["alert_type", "severity"],
)

# =============================================================================
# Retraining Metrics
# =============================================================================
RETRAINING_JOBS_TOTAL = Counter(
    "sentinel_retraining_jobs_total",
    "Total number of retraining jobs",
    labelnames=["trigger_reason", "status"],
)

RETRAINING_DURATION = Histogram(
    "sentinel_retraining_duration_seconds",
    "Duration of retraining jobs",
    buckets=(60, 300, 600, 1800, 3600, 7200),
)

# =============================================================================
# System Metrics
# =============================================================================
REQUEST_COUNT = Counter(
    "sentinel_http_requests_total",
    "Total HTTP requests",
    labelnames=["method", "endpoint", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "sentinel_http_request_duration_seconds",
    "HTTP request latency",
    labelnames=["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

ACTIVE_MODELS = Gauge(
    "sentinel_active_models",
    "Number of models currently in production",
)

DB_POOL_SIZE = Gauge(
    "sentinel_db_pool_size",
    "Current database connection pool size",
)
