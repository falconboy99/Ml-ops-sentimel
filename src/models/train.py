"""
MLOps Sentinel — Model Training Pipeline.

Trains a RandomForestClassifier on the Iris dataset, logs everything
to MLflow (params, metrics, model, artifacts), and registers the model.

Usage:
    python -m src.models.train
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.common.logger import get_logger, setup_logging

logger = get_logger(__name__)

# Artifacts directory
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


def train_model(
    tracking_uri: str = "http://localhost:5000",
    experiment_name: str = "sentinel-iris-classifier",
    model_name: str = "sentinel-classifier",
    n_estimators: int = 100,
    max_depth: int | None = 10,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train, evaluate, and register a model.

    Args:
        tracking_uri: MLflow tracking server URI.
        experiment_name: MLflow experiment name.
        model_name: Name for model registry.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum tree depth.
        test_size: Test split ratio.
        random_state: Random seed.

    Returns:
        Dict with run_id, model_version, and metrics.
    """
    # Set MLflow tracking
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Load data
    iris = load_iris()
    feature_names = [name.replace(" ", "_").replace("(cm)", "cm") for name in iris.feature_names]
    target_names = list(iris.target_names)

    df = pd.DataFrame(iris.data, columns=feature_names)
    df["target"] = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=test_size, random_state=random_state, stratify=iris.target
    )

    # Save reference data for drift detection
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    reference_df = pd.DataFrame(X_train, columns=feature_names)
    reference_df["target"] = y_train
    reference_df.to_csv(ARTIFACTS_DIR / "reference_data.csv", index=False)

    # Save feature schema
    feature_schema = {
        "features": feature_names,
        "target": "target",
        "target_names": target_names,
        "n_features": len(feature_names),
    }
    with open(ARTIFACTS_DIR / "feature_schema.json", "w") as f:
        json.dump(feature_schema, f, indent=2)

    logger.info("reference_data_saved", path=str(ARTIFACTS_DIR / "reference_data.csv"))

    # Train with MLflow tracking
    with mlflow.start_run() as run:
        # Log parameters
        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
            "random_state": random_state,
            "n_features": len(feature_names),
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
        })

        # Train model
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        # Evaluate
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(y_test, y_pred, average="macro"),
            "recall_macro": recall_score(y_test, y_pred, average="macro"),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
        }

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log classification report
        report = classification_report(y_test, y_pred, target_names=target_names)
        mlflow.log_text(report, "classification_report.txt")

        # Log feature importances
        importances = dict(zip(feature_names, clf.feature_importances_.tolist()))
        mlflow.log_dict(importances, "feature_importances.json")

        # Log model with signature
        from mlflow.models.signature import infer_signature

        signature = infer_signature(X_train, clf.predict(X_train))

        model_info = mlflow.sklearn.log_model(
            clf,
            artifact_path="model",
            signature=signature,
            registered_model_name=model_name,
            input_example=X_test[:1],
        )

        # Log reference data as artifact
        mlflow.log_artifact(str(ARTIFACTS_DIR / "reference_data.csv"))
        mlflow.log_artifact(str(ARTIFACTS_DIR / "feature_schema.json"))

        run_id = run.info.run_id

        logger.info(
            "model_trained",
            run_id=run_id,
            model_uri=model_info.model_uri,
            metrics=metrics,
        )

        return {
            "run_id": run_id,
            "model_uri": model_info.model_uri,
            "metrics": metrics,
            "feature_names": feature_names,
            "target_names": target_names,
        }


if __name__ == "__main__":
    setup_logging(log_level="INFO", json_format=False)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    result = train_model(tracking_uri=tracking_uri)

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Run ID:    {result['run_id']}")
    print(f"  Model URI: {result['model_uri']}")
    print(f"  Accuracy:  {result['metrics']['accuracy']:.4f}")
    print(f"  F1 Score:  {result['metrics']['f1_macro']:.4f}")
    print("=" * 60)
