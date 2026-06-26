"""
MLOps Sentinel — Prediction Repository.

Data access layer for prediction logging and retrieval.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import pandas as pd
# pyrefly: ignore [missing-import]
from sqlalchemy import select, func, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Prediction


class PredictionRepository:
    """Handles all prediction-related database operations."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, prediction: Prediction) -> Prediction:
        """Insert a new prediction record."""
        self.session.add(prediction)
        await self.session.flush()
        return prediction

    async def create_batch(self, predictions: list[Prediction]) -> list[Prediction]:
        """Insert multiple prediction records."""
        self.session.add_all(predictions)
        await self.session.flush()
        return predictions

    async def get_by_id(self, prediction_id: uuid.UUID) -> Prediction | None:
        """Fetch a single prediction by ID."""
        result = await self.session.execute(
            select(Prediction).where(Prediction.id == prediction_id)
        )
        return result.scalar_one_or_none()

    async def get_by_request_id(self, request_id: str) -> Prediction | None:
        """Fetch a prediction by its request ID."""
        result = await self.session.execute(
            select(Prediction).where(Prediction.request_id == request_id)
        )
        return result.scalar_one_or_none()

    async def get_recent(
        self,
        model_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Prediction]:
        """Fetch recent predictions for a model, newest first."""
        result = await self.session.execute(
            select(Prediction)
            .where(Prediction.model_id == model_id)
            .order_by(Prediction.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def get_by_window(
        self,
        model_id: uuid.UUID,
        start: datetime,
        end: datetime,
    ) -> list[Prediction]:
        """Fetch predictions within a time window."""
        result = await self.session.execute(
            select(Prediction)
            .where(
                Prediction.model_id == model_id,
                Prediction.created_at >= start,
                Prediction.created_at <= end,
            )
            .order_by(Prediction.created_at.asc())
        )
        return list(result.scalars().all())

    async def get_features_as_dataframe(
        self,
        model_id: uuid.UUID,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Fetch prediction features as a DataFrame for drift analysis."""
        predictions = await self.get_by_window(model_id, start, end)
        if not predictions:
            return pd.DataFrame()

        records = []
        for pred in predictions:
            row = {**pred.input_features}
            row["prediction"] = pred.output_prediction.get("prediction")
            row["probability"] = pred.prediction_probability
            if pred.ground_truth is not None:
                row["ground_truth"] = pred.ground_truth
            records.append(row)

        return pd.DataFrame(records)

    async def update_ground_truth(
        self,
        prediction_id: uuid.UUID,
        ground_truth: str,
    ) -> bool:
        """Update ground truth for a prediction (async feedback)."""
        result = await self.session.execute(
            update(Prediction)
            .where(Prediction.id == prediction_id)
            .values(ground_truth=ground_truth)
        )
        return result.rowcount > 0  # type: ignore[return-value]

    async def count_by_model(
        self,
        model_id: uuid.UUID,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> int:
        """Count predictions for a model, optionally within a window."""
        query = select(func.count(Prediction.id)).where(
            Prediction.model_id == model_id
        )
        if start:
            query = query.where(Prediction.created_at >= start)
        if end:
            query = query.where(Prediction.created_at <= end)
        result = await self.session.execute(query)
        return result.scalar_one()

    async def get_avg_latency(
        self,
        model_id: uuid.UUID,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> float | None:
        """Get average prediction latency for a model."""
        query = select(func.avg(Prediction.latency_ms)).where(
            Prediction.model_id == model_id
        )
        if start:
            query = query.where(Prediction.created_at >= start)
        if end:
            query = query.where(Prediction.created_at <= end)
        result = await self.session.execute(query)
        return result.scalar_one()
