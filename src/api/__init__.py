"""
MLOps Sentinel — API Configuration.

Pydantic Settings for the FastAPI application. All configuration is loaded
from environment variables with sensible defaults for local development.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    app_name: str = "MLOps Sentinel"
    app_env: str = "development"
    app_debug: bool = True
    app_version: str = "1.0.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    api_key: str = "dev-api-key-change-in-production"
    log_level: str = "INFO"

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------
    database_url: str = "postgresql+asyncpg://sentinel:sentinel_secure_password_change_me@localhost:5432/mlops_sentinel"
    database_url_sync: str = "postgresql://sentinel:sentinel_secure_password_change_me@localhost:5432/mlops_sentinel"
    db_pool_size: int = Field(default=20, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, alias="DB_MAX_OVERFLOW")

    # -------------------------------------------------------------------------
    # MLflow
    # -------------------------------------------------------------------------
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_artifact_root: str = "/mlflow/artifacts"

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model_name: str = "sentinel-classifier"
    model_stage: str = "Production"
    reference_data_path: str = "src/models/artifacts/reference_data.csv"

    # -------------------------------------------------------------------------
    # Monitoring Thresholds
    # -------------------------------------------------------------------------
    drift_threshold: float = 0.15
    performance_degradation_threshold: float = 0.05
    data_quality_threshold: float = 0.1
    monitoring_window_hours: int = 24
    monitoring_min_samples: int = 100

    # -------------------------------------------------------------------------
    # Alerting — Slack
    # -------------------------------------------------------------------------
    slack_webhook_url: str = ""
    slack_channel: str = "#mlops-alerts"
    slack_enabled: bool = False

    # -------------------------------------------------------------------------
    # Alerting — Email
    # -------------------------------------------------------------------------
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""
    email_enabled: bool = False

    # -------------------------------------------------------------------------
    # Alert Cooldown
    # -------------------------------------------------------------------------
    alert_cooldown_minutes: int = 60

    # -------------------------------------------------------------------------
    # Retraining
    # -------------------------------------------------------------------------
    retrain_on_drift: bool = True
    retrain_min_improvement: float = 0.02
    retrain_max_concurrent: int = 1


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
