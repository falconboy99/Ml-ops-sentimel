"""
MLOps Sentinel — Model Evaluation Pipeline.

Evaluates a trained model and logs metrics to MLflow.
"""

from __future__ import annotations

import os
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.common.logger import get_logger, setup_logging

logger = get_logger(__name__)


def evaluate_model(
    model_uri: str,
    test_data: pd.DataFrame,
    target_column: str = "target",
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a model on test data.

    Args:
        model_uri: MLflow model URI.
        test_data: DataFrame with features and target.
        target_column: Name of the target column.
        feature_columns: Feature column names (auto-detected if None).

    Returns:
        Dict with evaluation metrics.
    """
    if feature_columns is None:
        feature_columns = [c for c in test_data.columns if c != target_column]

    X_test = test_data[feature_columns].values
    y_test = test_data[target_column].values

    # Load model
    model = mlflow.pyfunc.load_model(model_uri)
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)

    logger.info("model_evaluated", model_uri=model_uri, metrics=metrics)

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "n_samples": len(y_test),
    }


def compare_models(
    current_metrics: dict[str, float],
    new_metrics: dict[str, float],
    primary_metric: str = "f1_macro",
    min_improvement: float = 0.02,
) -> dict[str, Any]:
    """Compare two models to determine if the new one is better.

    Args:
        current_metrics: Metrics of the current production model.
        new_metrics: Metrics of the new candidate model.
        primary_metric: Which metric to use for comparison.
        min_improvement: Minimum improvement required to promote.

    Returns:
        Dict with comparison results.
    """
    current_score = current_metrics.get(primary_metric, 0)
    new_score = new_metrics.get(primary_metric, 0)
    improvement = new_score - current_score
    is_better = improvement >= min_improvement

    result = {
        "primary_metric": primary_metric,
        "current_score": current_score,
        "new_score": new_score,
        "improvement": improvement,
        "min_improvement_required": min_improvement,
        "is_better": is_better,
        "recommendation": "promote" if is_better else "keep_current",
    }

    logger.info("model_comparison", **result)
    return result


if __name__ == "__main__":
    setup_logging(log_level="INFO", json_format=False)
    print("Run evaluation with: evaluate_model(model_uri, test_data)")
