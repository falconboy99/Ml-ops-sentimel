"""
MLOps Sentinel — Monitoring Repository.

Data access layer for drift reports and performance metrics.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import DriftReport, PerformanceMetric


class MonitoringRepository:
    """Handles drift report and performance metric database operations."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # -------------------------------------------------------------------------
    # Drift Reports
    # -------------------------------------------------------------------------

    async def create_drift_report(self, report: DriftReport) -> DriftReport:
        """Insert a new drift report."""
        self.session.add(report)
        await self.session.flush()
        return report

    async def get_latest_drift_report(
        self,
        model_id: uuid.UUID,
        drift_type: str | None = None,
    ) -> DriftReport | None:
        """Get the most recent drift report for a model."""
        query = (
            select(DriftReport)
            .where(DriftReport.model_id == model_id)
            .order_by(DriftReport.created_at.desc())
            .limit(1)
        )
        if drift_type:
            query = query.where(DriftReport.drift_type == drift_type)
        result = await self.session.execute(query)
        return result.scalar_one_or_none()

    async def get_drift_history(
        self,
        model_id: uuid.UUID,
        drift_type: str | None = None,
        limit: int = 50,
    ) -> list[DriftReport]:
        """Fetch drift report history for a model."""
        query = (
            select(DriftReport)
            .where(DriftReport.model_id == model_id)
            .order_by(DriftReport.created_at.desc())
            .limit(limit)
        )
        if drift_type:
            query = query.where(DriftReport.drift_type == drift_type)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_drift_reports_in_window(
        self,
        model_id: uuid.UUID,
        start: datetime,
        end: datetime,
    ) -> list[DriftReport]:
        """Fetch drift reports within a time window."""
        result = await self.session.execute(
            select(DriftReport)
            .where(
                DriftReport.model_id == model_id,
                DriftReport.created_at >= start,
                DriftReport.created_at <= end,
            )
            .order_by(DriftReport.created_at.asc())
        )
        return list(result.scalars().all())

    async def count_drifts(
        self,
        model_id: uuid.UUID,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> int:
        """Count detected drifts for a model."""
        query = select(func.count(DriftReport.id)).where(
            DriftReport.model_id == model_id,
            DriftReport.is_drifted.is_(True),
        )
        if start:
            query = query.where(DriftReport.created_at >= start)
        if end:
            query = query.where(DriftReport.created_at <= end)
        result = await self.session.execute(query)
        return result.scalar_one()

    # -------------------------------------------------------------------------
    # Performance Metrics
    # -------------------------------------------------------------------------

    async def create_performance_metric(
        self, metric: PerformanceMetric
    ) -> PerformanceMetric:
        """Insert a new performance metric record."""
        self.session.add(metric)
        await self.session.flush()
        return metric

    async def create_performance_metrics_batch(
        self, metrics: list[PerformanceMetric]
    ) -> list[PerformanceMetric]:
        """Insert multiple performance metric records."""
        self.session.add_all(metrics)
        await self.session.flush()
        return metrics

    async def get_latest_performance(
        self,
        model_id: uuid.UUID,
        metric_name: str | None = None,
    ) -> list[PerformanceMetric]:
        """Get the most recent performance metrics for a model."""
        if metric_name:
            result = await self.session.execute(
                select(PerformanceMetric)
                .where(
                    PerformanceMetric.model_id == model_id,
                    PerformanceMetric.metric_name == metric_name,
                )
                .order_by(PerformanceMetric.created_at.desc())
                .limit(1)
            )
        else:
            # Get latest of each metric type using a subquery
            subquery = (
                select(
                    PerformanceMetric.metric_name,
                    func.max(PerformanceMetric.created_at).label("latest"),
                )
                .where(PerformanceMetric.model_id == model_id)
                .group_by(PerformanceMetric.metric_name)
                .subquery()
            )
            result = await self.session.execute(
                select(PerformanceMetric)
                .join(
                    subquery,
                    (PerformanceMetric.metric_name == subquery.c.metric_name)
                    & (PerformanceMetric.created_at == subquery.c.latest),
                )
                .where(PerformanceMetric.model_id == model_id)
            )
        return list(result.scalars().all())

    async def get_performance_history(
        self,
        model_id: uuid.UUID,
        metric_name: str,
        limit: int = 50,
    ) -> list[PerformanceMetric]:
        """Fetch performance metric history."""
        result = await self.session.execute(
            select(PerformanceMetric)
            .where(
                PerformanceMetric.model_id == model_id,
                PerformanceMetric.metric_name == metric_name,
            )
            .order_by(PerformanceMetric.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
