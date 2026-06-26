"""
MLOps Sentinel — Constants and Enums.

Centralized constants used across the platform.
"""

from __future__ import annotations

from enum import StrEnum


# =============================================================================
# Model Lifecycle
# =============================================================================
class ModelStatus(StrEnum):
    """Model lifecycle stages."""
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


# =============================================================================
# Drift Types
# =============================================================================
class DriftType(StrEnum):
    """Types of drift that can be detected."""
    DATA = "data"
    CONCEPT = "concept"
    TARGET = "target"
    PREDICTION = "prediction"


# =============================================================================
# Alert Configuration
# =============================================================================
class AlertType(StrEnum):
    """Types of alerts the platform can raise."""
    DRIFT = "drift"
    PERFORMANCE = "performance"
    DATA_QUALITY = "data_quality"
    SYSTEM = "system"
    RETRAINING = "retraining"


class AlertSeverity(StrEnum):
    """Alert severity levels."""
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class AlertChannel(StrEnum):
    """Alert delivery channels."""
    SLACK = "slack"
    EMAIL = "email"
    BOTH = "both"


class AlertStatus(StrEnum):
    """Alert lifecycle states."""
    TRIGGERED = "triggered"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


# =============================================================================
# Retraining
# =============================================================================
class RetrainingStatus(StrEnum):
    """Retraining job states."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RetrainingTrigger(StrEnum):
    """What triggered the retraining."""
    DRIFT = "drift"
    PERFORMANCE = "performance"
    SCHEDULED = "scheduled"
    MANUAL = "manual"


# =============================================================================
# Performance Metrics
# =============================================================================
class MetricName(StrEnum):
    """Standard ML performance metric names."""
    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    RMSE = "rmse"
    MAE = "mae"
    AUC_ROC = "auc_roc"
    LOG_LOSS = "log_loss"


# =============================================================================
# API Constants
# =============================================================================
API_V1_PREFIX = "/api/v1"
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 500
MAX_BATCH_SIZE = 1000

# =============================================================================
# Default Thresholds
# =============================================================================
DEFAULT_DRIFT_THRESHOLD = 0.15
DEFAULT_PERFORMANCE_DEGRADATION_THRESHOLD = 0.05
DEFAULT_DATA_QUALITY_THRESHOLD = 0.1
DEFAULT_MONITORING_WINDOW_HOURS = 24
DEFAULT_MIN_SAMPLES = 100
DEFAULT_ALERT_COOLDOWN_MINUTES = 60
