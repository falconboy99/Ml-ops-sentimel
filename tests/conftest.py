"""
MLOps Sentinel — Test Configuration.

Shared fixtures for unit, integration, and e2e tests.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


@pytest.fixture
def iris_data():
    """Load Iris dataset as DataFrames."""
    iris = load_iris()
    feature_names = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]

    X = pd.DataFrame(iris.data, columns=feature_names)
    y = pd.Series(iris.target, name="target")

    return X, y, feature_names


@pytest.fixture
def trained_model(iris_data):
    """Provide a trained RandomForest model."""
    X, y, _ = iris_data
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    return clf


@pytest.fixture
def reference_data(iris_data):
    """Provide reference data for drift detection."""
    X, y, _ = iris_data
    df = X.copy()
    df["target"] = y
    return df


@pytest.fixture
def drifted_data(reference_data):
    """Provide data with artificial drift."""
    df = reference_data.copy()
    np.random.seed(42)
    df["sepal_length_cm"] += np.random.normal(2.0, 0.5, len(df))
    df["petal_length_cm"] *= 1.5
    return df


@pytest.fixture
def sample_features():
    """Provide sample feature dict for predictions."""
    return {
        "sepal_length_cm": 5.1,
        "sepal_width_cm": 3.5,
        "petal_length_cm": 1.4,
        "petal_width_cm": 0.2,
    }


@pytest.fixture
def sample_model_id():
    """Provide a sample model UUID."""
    return uuid.uuid4()


@pytest.fixture
def baseline_metrics():
    """Provide baseline metrics for performance monitoring."""
    return {
        "accuracy": 0.967,
        "precision_macro": 0.952,
        "recall_macro": 0.948,
        "f1_macro": 0.955,
    }


@pytest.fixture
def mock_db_session():
    """Provide a mocked async database session."""
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.close = AsyncMock()
    return session
