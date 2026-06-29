"""
MLOps Sentinel — Prediction Routes.

Endpoints for single and batch predictions, ground truth submission,
and SHAP explanations.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from src.api.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    GroundTruthRequest,
    GroundTruthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.api.services.logging_service import log_prediction
from src.api.services.prediction_service import get_prediction_service
from src.common.constants import API_V1_PREFIX
from src.common.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix=f"{API_V1_PREFIX}/predict", tags=["Predictions"])

# Placeholder model_id for development (set at startup)
_default_model_id = uuid.uuid4()


@router.post("", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
) -> PredictionResponse:
    """Run a single prediction.

    Logs the prediction asynchronously to avoid blocking the response.
    """
    svc = get_prediction_service()
    if not svc.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Generate request ID if not provided
    request_id = request.request_id or str(uuid.uuid4())

    # Run prediction
    try:
        result = svc.predict(request.features)
    except Exception as e:
        logger.error("prediction_failed", error=str(e), request_id=request_id)
        raise HTTPException(status_code=500, detail="Prediction failed")

    prediction_id = uuid.uuid4()

    # Log prediction asynchronously
    client_ip = http_request.client.host if http_request.client else None
    background_tasks.add_task(
        log_prediction,
        model_id=_default_model_id,
        input_features=request.features,
        output_prediction={"prediction": result["prediction"]},
        prediction_probability=result["probability"],
        latency_ms=result["latency_ms"],
        request_id=request_id,
        client_ip=client_ip,
    )

    # Optionally get SHAP explanation
    explanation = None
    if request.explain:
        try:
            from src.explainability.shap_explainer import ShapExplainer

            explainer = ShapExplainer()
            explanation = explainer.explain_prediction(
                svc.model, request.features, svc.feature_names
            )
        except Exception as e:
            logger.warning("shap_explanation_failed", error=str(e))

    model_info = svc.get_model_info()

    return PredictionResponse(
        prediction_id=prediction_id,
        request_id=request_id,
        prediction=result["prediction"],
        probability=result["probability"],
        probabilities=result["probabilities"],
        latency_ms=result["latency_ms"],
        model_name=model_info["model_name"],
        model_version=model_info["model_version"],
        explanation=explanation,
        timestamp=datetime.utcnow(),
    )


@router.post("/batch", response_model=BatchPredictionResponse)
async def batch_predict(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
) -> BatchPredictionResponse:
    """Run batch predictions."""
    svc = get_prediction_service()
    if not svc.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    request_id = request.request_id or str(uuid.uuid4())
    model_info = svc.get_model_info()

    results = svc.predict_batch(request.instances)

    predictions = []
    total_latency = 0.0

    for i, (instance, result) in enumerate(zip(request.instances, results)):
        pred_id = uuid.uuid4()
        total_latency += result["latency_ms"]

        predictions.append(
            PredictionResponse(
                prediction_id=pred_id,
                request_id=f"{request_id}_{i}",
                prediction=result["prediction"],
                probability=result["probability"],
                probabilities=result["probabilities"],
                latency_ms=result["latency_ms"],
                model_name=model_info["model_name"],
                model_version=model_info["model_version"],
                timestamp=datetime.utcnow(),
            )
        )

    return BatchPredictionResponse(
        request_id=request_id,
        predictions=predictions,
        total_count=len(predictions),
        total_latency_ms=round(total_latency, 3),
        avg_latency_ms=round(total_latency / len(predictions), 3) if predictions else 0,
    )


@router.post("/{prediction_id}/ground-truth", response_model=GroundTruthResponse)
async def submit_ground_truth(
    prediction_id: uuid.UUID,
    request: GroundTruthRequest,
) -> GroundTruthResponse:
    """Submit ground truth label for a prediction.

    This enables performance monitoring by providing actual outcomes.
    """
    try:
        from src.db import get_db
        from src.db.repositories.prediction_repo import PredictionRepository

        db = get_db()
        async with db.session() as session:
            repo = PredictionRepository(session)
            updated = await repo.update_ground_truth(prediction_id, request.ground_truth)

        return GroundTruthResponse(
            prediction_id=prediction_id,
            ground_truth=request.ground_truth,
            updated=updated,
        )
    except Exception as e:
        logger.error(
            "ground_truth_update_failed",
            error=str(e),
            prediction_id=str(prediction_id),
        )
        raise HTTPException(status_code=500, detail="Failed to update ground truth")


@router.get("/{prediction_id}/explain")
async def explain_prediction(prediction_id: uuid.UUID) -> dict:
    """Get SHAP explanation for a specific prediction."""
    try:
        from src.db import get_db
        from src.db.repositories.prediction_repo import PredictionRepository
        from src.explainability.shap_explainer import ShapExplainer

        db = get_db()
        async with db.session() as session:
            repo = PredictionRepository(session)
            prediction = await repo.get_by_id(prediction_id)

        if not prediction:
            raise HTTPException(status_code=404, detail="Prediction not found")

        svc = get_prediction_service()
        explainer = ShapExplainer()
        explanation = explainer.explain_prediction(
            svc.model,
            prediction.input_features,
            svc.feature_names,
        )

        return {
            "prediction_id": str(prediction_id),
            "explanation": explanation,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("explanation_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to generate explanation")
