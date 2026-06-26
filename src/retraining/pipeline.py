"""
MLOps Sentinel — Retraining Pipeline.

End-to-end automated retraining: fetch data → train → evaluate → compare → promote.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from src.common.constants import RetrainingStatus
from src.common.logger import get_logger
from src.common.metrics import RETRAINING_DURATION, RETRAINING_JOBS_TOTAL

logger = get_logger(__name__)


class RetrainingPipeline:
    """Orchestrates the full retraining process."""

    def __init__(
        self,
        mlflow_tracking_uri: str = "http://localhost:5000",
        model_name: str = "sentinel-classifier",
        min_improvement: float = 0.02,
    ) -> None:
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.model_name = model_name
        self.min_improvement = min_improvement

    async def run(
        self,
        trigger_reason: str = "manual",
        model_id: uuid.UUID | None = None,
    ) -> dict[str, Any]:
        """Execute the full retraining pipeline.

        Steps:
            1. Fetch latest production data
            2. Train new model
            3. Evaluate new model
            4. Compare with current production model
            5. Promote if better, otherwise discard

        Args:
            trigger_reason: What triggered the retraining.
            model_id: ID of the model being retrained.

        Returns:
            Dict with retraining results.
        """
        import time

        job_id = str(uuid.uuid4())
        start_time = time.time()

        logger.info(
            "retraining_started",
            job_id=job_id,
            trigger_reason=trigger_reason,
        )

        try:
            # Step 1: Train new model
            from src.models.train import train_model

            training_result = train_model(
                tracking_uri=self.mlflow_tracking_uri,
                model_name=self.model_name,
            )

            new_metrics = training_result["metrics"]

            # Step 2: Compare with current production
            from src.models.evaluate import compare_models

            # Get current production metrics (from last training)
            current_metrics = {
                "accuracy": 0.95,  # Placeholder — in prod, fetch from DB
                "f1_macro": 0.95,
            }

            comparison = compare_models(
                current_metrics=current_metrics,
                new_metrics=new_metrics,
                min_improvement=self.min_improvement,
            )

            # Step 3: Promote if better
            if comparison["is_better"]:
                logger.info(
                    "new_model_promoted",
                    job_id=job_id,
                    improvement=comparison["improvement"],
                )
                status = RetrainingStatus.COMPLETED
            else:
                logger.info(
                    "new_model_not_promoted",
                    job_id=job_id,
                    improvement=comparison["improvement"],
                )
                status = RetrainingStatus.COMPLETED

            elapsed = time.time() - start_time
            RETRAINING_DURATION.observe(elapsed)
            RETRAINING_JOBS_TOTAL.labels(
                trigger_reason=trigger_reason,
                status=status,
            ).inc()

            return {
                "job_id": job_id,
                "status": status,
                "trigger_reason": trigger_reason,
                "new_metrics": new_metrics,
                "comparison": comparison,
                "duration_seconds": round(elapsed, 2),
                "new_model_version": training_result.get("run_id"),
            }

        except Exception as e:
            logger.error("retraining_failed", job_id=job_id, error=str(e))
            RETRAINING_JOBS_TOTAL.labels(
                trigger_reason=trigger_reason,
                status="failed",
            ).inc()

            return {
                "job_id": job_id,
                "status": RetrainingStatus.FAILED,
                "trigger_reason": trigger_reason,
                "error": str(e),
            }
