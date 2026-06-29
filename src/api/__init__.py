"""
MLOps Sentinel — API Configuration.

Pydantic Settings for the FastAPI application. All configuration is loaded
from environment variables with sensible defaults for local development.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Known insecure placeholder values that must never reach a production deployment.
_INSECURE_API_KEYS = {
    "",
    "dev-api-key-change-in-production",
    "your-secret-api-key-change-in-production",
}
_INSECURE_DB_MARKER = "sentinel_secure_password_change_me"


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

    # Comma-separated list of allowed CORS origins (no wildcard with credentials).
    cors_allow_origins: str = "http://localhost:3000,http://localhost:8501"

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

    # -------------------------------------------------------------------------
    # Derived / validation
    # -------------------------------------------------------------------------
    @property
    def cors_origins_list(self) -> list[str]:
        """Allowed CORS origins as a list, parsed from the comma-separated setting."""
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @model_validator(mode="after")
    def _enforce_production_security(self) -> "Settings":
        """Refuse to start with insecure defaults in a production environment."""
        if self.app_env.lower() == "production":
            errors = []
            if self.app_debug:
                errors.append("APP_DEBUG must be false in production")
            if self.api_key in _INSECURE_API_KEYS:
                errors.append("API_KEY must be set to a strong, non-default value")
            if _INSECURE_DB_MARKER in self.database_url or _INSECURE_DB_MARKER in self.database_url_sync:
                errors.append("Database password must be changed from the default")
            if "*" in self.cors_origins_list:
                errors.append("CORS origins must not include a wildcard in production")
            if errors:
                raise ValueError(
                    "Insecure production configuration: " + "; ".join(errors)
                )
        return self


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
