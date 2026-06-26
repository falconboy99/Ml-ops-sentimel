"""
MLOps Sentinel — SQLAlchemy ORM Models.

Defines all database tables for the platform:
  - MLModel: Registered ML models and their versions
  - Prediction: Logged prediction requests and responses
  - DriftReport: Data/concept/target drift detection results
  - PerformanceMetric: Model performance tracking over time
  - Alert: Alert history and lifecycle
  - ShapExplanation: Per-prediction SHAP explanations
  - RetrainingJob: Automated retraining job tracking
"""

from __future__ import annotations

import uuid
from datetime import datetime

# pyrefly: ignore [missing-import]
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import INET, JSONB, UUID
# pyrefly: ignore [missing-import]
from sqlalchemy.orm import Mapped, mapped_column, relationship

# pyrefly: ignore [missing-import]
from src.db import Base


class MLModel(Base):
    """Registered ML model with version tracking."""

    __tablename__ = "models"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(50), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(255))
    mlflow_model_uri: Mapped[str | None] = mapped_column(String(512))
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="staging", index=True
    )
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    predictions: Mapped[list[Prediction]] = relationship(back_populates="model")
    drift_reports: Mapped[list[DriftReport]] = relationship(back_populates="model")
    performance_metrics: Mapped[list[PerformanceMetric]] = relationship(
        back_populates="model"
    )
    alerts: Mapped[list[Alert]] = relationship(back_populates="model")
    retraining_jobs: Mapped[list[RetrainingJob]] = relationship(back_populates="model")
    shap_explanations: Mapped[list[ShapExplanation]] = relationship(
        back_populates="model", foreign_keys="ShapExplanation.model_id"
    )

    __table_args__ = (
        Index("ix_models_name_version", "name", "version", unique=True),
    )

    def __repr__(self) -> str:
        return f"<MLModel(name={self.name!r}, version={self.version!r}, status={self.status!r})>"


class Prediction(Base):
    """Logged prediction request and response."""

    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    input_features: Mapped[dict] = mapped_column(JSONB, nullable=False)
    output_prediction: Mapped[dict] = mapped_column(JSONB, nullable=False)
    prediction_probability: Mapped[float | None] = mapped_column(Float)
    ground_truth: Mapped[str | None] = mapped_column(String(255))
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    request_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    client_ip: Mapped[str | None] = mapped_column(INET)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    # Relationships
    model: Mapped[MLModel] = relationship(back_populates="predictions")
    shap_explanation: Mapped[ShapExplanation | None] = relationship(
        back_populates="prediction"
    )

    __table_args__ = (
        Index("ix_predictions_model_created", "model_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Prediction(id={self.id!r}, model_id={self.model_id!r})>"


class DriftReport(Base):
    """Data/concept/target drift detection results."""

    __tablename__ = "drift_reports"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    drift_type: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    drift_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_drifted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    feature_drift_details: Mapped[dict | None] = mapped_column(JSONB)
    report_json: Mapped[dict | None] = mapped_column(JSONB)
    report_html_path: Mapped[str | None] = mapped_column(String(512))
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relationships
    model: Mapped[MLModel] = relationship(back_populates="drift_reports")

    __table_args__ = (
        Index("ix_drift_reports_model_type_created", "model_id", "drift_type", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<DriftReport(drift_type={self.drift_type!r}, "
            f"score={self.drift_score:.4f}, drifted={self.is_drifted})>"
        )


class PerformanceMetric(Base):
    """Model performance metrics tracked over time windows."""

    __tablename__ = "performance_metrics"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    metric_name: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_value: Mapped[float] = mapped_column(Float, nullable=False)
    degradation_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_degraded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relationships
    model: Mapped[MLModel] = relationship(back_populates="performance_metrics")

    __table_args__ = (
        Index(
            "ix_perf_metrics_model_metric_created",
            "model_id",
            "metric_name",
            "created_at",
        ),
    )


class Alert(Base):
    """Alert history and lifecycle tracking."""

    __tablename__ = "alerts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    alert_type: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="triggered", index=True
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict | None] = mapped_column(JSONB)
    triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Relationships
    model: Mapped[MLModel] = relationship(back_populates="alerts")

    __table_args__ = (
        Index("ix_alerts_model_status", "model_id", "status"),
        Index("ix_alerts_type_severity", "alert_type", "severity"),
    )


class ShapExplanation(Base):
    """Per-prediction SHAP value explanations."""

    __tablename__ = "shap_explanations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("predictions.id"),
        nullable=False,
        unique=True,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    shap_values: Mapped[dict] = mapped_column(JSONB, nullable=False)
    feature_importance: Mapped[dict] = mapped_column(JSONB, nullable=False)
    base_value: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relationships
    prediction: Mapped[Prediction] = relationship(back_populates="shap_explanation")
    model: Mapped[MLModel] = relationship(
        back_populates="shap_explanations", foreign_keys=[model_id]
    )


class RetrainingJob(Base):
    """Automated retraining job tracking."""

    __tablename__ = "retraining_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), nullable=False, index=True
    )
    trigger_reason: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="queued", index=True
    )
    old_metrics: Mapped[dict | None] = mapped_column(JSONB)
    new_metrics: Mapped[dict | None] = mapped_column(JSONB)
    new_model_version: Mapped[str | None] = mapped_column(String(50))
    logs: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relationships
    model: Mapped[MLModel] = relationship(back_populates="retraining_jobs")

    def __repr__(self) -> str:
        return (
            f"<RetrainingJob(model_id={self.model_id!r}, "
            f"status={self.status!r}, trigger={self.trigger_reason!r})>"
        )
