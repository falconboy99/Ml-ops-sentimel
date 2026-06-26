"""
MLOps Sentinel — Alert Repository.

Data access layer for alerts and their lifecycle management.
"""

from __future__ import annotations

import uuid
from datetime import datetime

# pyrefly: ignore [missing-import]
from sqlalchemy import select, func, update
# pyrefly: ignore [missing-import]
from sqlalchemy.ext.asyncio import AsyncSession

# pyrefly: ignore [missing-import]
from src.db.models import Alert


class AlertRepository:
    """Handles alert-related database operations."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, alert: Alert) -> Alert:
        """Insert a new alert."""
        self.session.add(alert)
        await self.session.flush()
        return alert

    async def get_by_id(self, alert_id: uuid.UUID) -> Alert | None:
        """Fetch a single alert by ID."""
        result = await self.session.execute(
            select(Alert).where(Alert.id == alert_id)
        )
        return result.scalar_one_or_none()

    async def get_recent(
        self,
        model_id: uuid.UUID | None = None,
        status: str | None = None,
        severity: str | None = None,
        alert_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Alert]:
        """Fetch recent alerts with optional filters."""
        query = select(Alert).order_by(Alert.triggered_at.desc())

        if model_id:
            query = query.where(Alert.model_id == model_id)
        if status:
            query = query.where(Alert.status == status)
        if severity:
            query = query.where(Alert.severity == severity)
        if alert_type:
            query = query.where(Alert.alert_type == alert_type)

        query = query.limit(limit).offset(offset)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def acknowledge(self, alert_id: uuid.UUID) -> bool:
        """Mark an alert as acknowledged."""
        result = await self.session.execute(
            update(Alert)
            .where(Alert.id == alert_id, Alert.status == "triggered")
            .values(
                status="acknowledged",
                acknowledged_at=func.now(),
            )
        )
        return result.rowcount > 0  # type: ignore[return-value]

    async def resolve(self, alert_id: uuid.UUID) -> bool:
        """Mark an alert as resolved."""
        result = await self.session.execute(
            update(Alert)
            .where(
                Alert.id == alert_id,
                Alert.status.in_(["triggered", "acknowledged"]),
            )
            .values(
                status="resolved",
                resolved_at=func.now(),
            )
        )
        return result.rowcount > 0  # type: ignore[return-value]

    async def count_active(
        self,
        model_id: uuid.UUID | None = None,
    ) -> int:
        """Count active (non-resolved) alerts."""
        query = select(func.count(Alert.id)).where(
            Alert.status.in_(["triggered", "acknowledged"])
        )
        if model_id:
            query = query.where(Alert.model_id == model_id)
        result = await self.session.execute(query)
        return result.scalar_one()

    async def get_last_alert(
        self,
        model_id: uuid.UUID,
        alert_type: str,
    ) -> Alert | None:
        """Get the most recent alert of a specific type for cooldown checking."""
        result = await self.session.execute(
            select(Alert)
            .where(
                Alert.model_id == model_id,
                Alert.alert_type == alert_type,
            )
            .order_by(Alert.triggered_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def count_by_severity(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> dict[str, int]:
        """Count alerts grouped by severity."""
        query = select(
            Alert.severity,
            func.count(Alert.id),
        ).group_by(Alert.severity)

        if start:
            query = query.where(Alert.triggered_at >= start)
        if end:
            query = query.where(Alert.triggered_at <= end)

        result = await self.session.execute(query)
        return dict(result.all())
