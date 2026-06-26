"""
MLOps Sentinel — Prediction Logging Service.

Async background logging of prediction requests to PostgreSQL.
Decoupled from the inference path to avoid adding latency.
"""

from __future__ import annotations

import uuid
from typing import Any

from src.common.logger import get_logger
from src.db import get_db
from src.db.models import Prediction

logger = get_logger(__name__)


async def log_prediction(
    model_id: uuid.UUID,
    input_features: dict[str, Any],
    output_prediction: dict[str, Any],
    prediction_probability: float | None,
    latency_ms: float,
    request_id: str,
    client_ip: str | None = None,
) -> uuid.UUID:
    """Log a prediction to the database asynchronously.

    This is designed to be called as a FastAPI BackgroundTask so it
    doesn't block the prediction response.

    Args:
        model_id: UUID of the model that made the prediction.
        input_features: Raw input features.
        output_prediction: Model output.
        prediction_probability: Max prediction probability.
        latency_ms: Inference latency in milliseconds.
        request_id: Unique request identifier.
        client_ip: Client IP address.

    Returns:
        UUID of the created prediction record.
    """
    prediction_id = uuid.uuid4()

    try:
        db = get_db()
        async with db.session() as session:
            prediction = Prediction(
                id=prediction_id,
                model_id=model_id,
                input_features=input_features,
                output_prediction=output_prediction,
                prediction_probability=prediction_probability,
                latency_ms=latency_ms,
                request_id=request_id,
                client_ip=client_ip,
            )
            session.add(prediction)

        logger.debug(
            "prediction_logged",
            prediction_id=str(prediction_id),
            request_id=request_id,
            latency_ms=latency_ms,
        )
    except Exception as e:
        logger.error(
            "prediction_logging_failed",
            error=str(e),
            request_id=request_id,
        )

    return prediction_id


async def log_prediction_batch(
    model_id: uuid.UUID,
    predictions_data: list[dict[str, Any]],
) -> list[uuid.UUID]:
    """Log a batch of predictions to the database.

    Args:
        model_id: UUID of the model.
        predictions_data: List of prediction data dicts.

    Returns:
        List of created prediction UUIDs.
    """
    prediction_ids = []

    try:
        db = get_db()
        async with db.session() as session:
            for data in predictions_data:
                pred_id = uuid.uuid4()
                prediction = Prediction(
                    id=pred_id,
                    model_id=model_id,
                    input_features=data["input_features"],
                    output_prediction=data["output_prediction"],
                    prediction_probability=data.get("prediction_probability"),
                    latency_ms=data["latency_ms"],
                    request_id=data["request_id"],
                    client_ip=data.get("client_ip"),
                )
                session.add(prediction)
                prediction_ids.append(pred_id)

        logger.debug(
            "batch_predictions_logged",
            count=len(prediction_ids),
        )
    except Exception as e:
        logger.error(
            "batch_prediction_logging_failed",
            error=str(e),
            count=len(predictions_data),
        )

    return prediction_ids
