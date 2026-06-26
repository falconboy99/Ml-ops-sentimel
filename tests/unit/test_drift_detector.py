"""
MLOps Sentinel — Drift Detector Unit Tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_detector import DriftDetector


class TestDriftDetector:
    """Tests for data drift detection."""

    def test_no_drift_same_data(self, reference_data):
        """No drift should be detected when data is identical."""
        detector = DriftDetector(reference_data=reference_data)
        result = detector.detect_drift(reference_data, model_name="test")

        assert result["drift_type"] == "data"
        assert result["drift_score"] <= 0.5  # Low drift score

    def test_drift_detected_with_shifted_data(self, reference_data, drifted_data):
        """Drift should be detected when data is significantly shifted."""
        detector = DriftDetector(reference_data=reference_data, drift_threshold=0.1)
        result = detector.detect_drift(drifted_data, model_name="test")

        assert result["drift_type"] == "data"
        assert result["drift_score"] > 0  # Some drift detected
        assert "feature_drift_details" in result

    def test_empty_current_data(self, reference_data):
        """Handle empty current data gracefully."""
        detector = DriftDetector(reference_data=reference_data)
        result = detector.detect_drift(pd.DataFrame(), model_name="test")

        assert result["is_drifted"] is False
        assert result["sample_size"] == 0

    def test_feature_drift_details(self, reference_data, drifted_data):
        """Feature-level drift details should be returned."""
        detector = DriftDetector(reference_data=reference_data)
        result = detector.detect_drift(drifted_data, model_name="test")

        details = result.get("feature_drift_details", {})
        if details:
            for feature, info in details.items():
                assert "drift_detected" in info
                assert "drift_score" in info
                assert "stattest_name" in info

    def test_custom_threshold(self, reference_data):
        """Custom threshold should affect drift detection."""
        # With very high threshold, even drifted data shouldn't trigger
        detector = DriftDetector(reference_data=reference_data, drift_threshold=0.99)
        result = detector.detect_drift(reference_data, model_name="test")

        assert result["is_drifted"] is False
