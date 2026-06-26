"""
MLOps Sentinel — Alert Manager Unit Tests.
"""

from __future__ import annotations

import uuid

import pytest

from src.alerting.alert_manager import AlertManager
from src.alerting.alert_rules import evaluate_rules, AlertRule
from src.common.constants import AlertSeverity, AlertType


class TestAlertRules:
    """Tests for alert rule evaluation."""

    def test_rule_triggered(self):
        """Rule should trigger when metric exceeds threshold."""
        rules = [
            AlertRule(
                name="test_rule",
                alert_type=AlertType.DRIFT,
                metric="drift_score",
                threshold=0.15,
                operator=">=",
                severity=AlertSeverity.WARNING,
            ),
        ]

        result = evaluate_rules({"drift_score": 0.20}, rules)
        assert len(result) == 1
        assert result[0]["rule_name"] == "test_rule"

    def test_rule_not_triggered(self):
        """Rule should not trigger when metric is within threshold."""
        rules = [
            AlertRule(
                name="test_rule",
                alert_type=AlertType.DRIFT,
                metric="drift_score",
                threshold=0.15,
                operator=">=",
                severity=AlertSeverity.WARNING,
            ),
        ]

        result = evaluate_rules({"drift_score": 0.10}, rules)
        assert len(result) == 0

    def test_missing_metric(self):
        """Rule should not trigger when metric is not present."""
        rules = [
            AlertRule(
                name="test_rule",
                alert_type=AlertType.DRIFT,
                metric="nonexistent",
                threshold=0.15,
                operator=">=",
                severity=AlertSeverity.WARNING,
            ),
        ]

        result = evaluate_rules({"drift_score": 0.20}, rules)
        assert len(result) == 0

    def test_disabled_rule(self):
        """Disabled rules should not be evaluated."""
        rules = [
            AlertRule(
                name="test_rule",
                alert_type=AlertType.DRIFT,
                metric="drift_score",
                threshold=0.15,
                operator=">=",
                severity=AlertSeverity.WARNING,
                enabled=False,
            ),
        ]

        result = evaluate_rules({"drift_score": 0.50}, rules)
        assert len(result) == 0

    def test_multiple_rules_triggered(self):
        """Multiple rules can trigger simultaneously."""
        rules = [
            AlertRule(name="drift_warn", alert_type=AlertType.DRIFT,
                     metric="drift_score", threshold=0.15, operator=">=",
                     severity=AlertSeverity.WARNING),
            AlertRule(name="drift_crit", alert_type=AlertType.DRIFT,
                     metric="drift_score", threshold=0.30, operator=">=",
                     severity=AlertSeverity.CRITICAL),
        ]

        result = evaluate_rules({"drift_score": 0.35}, rules)
        assert len(result) == 2

    def test_different_operators(self):
        """Different comparison operators should work correctly."""
        assert evaluate_rules(
            {"value": 5},
            [AlertRule(name="t", alert_type=AlertType.DRIFT,
                      metric="value", threshold=3, operator=">")]
        )
        assert not evaluate_rules(
            {"value": 2},
            [AlertRule(name="t", alert_type=AlertType.DRIFT,
                      metric="value", threshold=3, operator=">")]
        )


class TestAlertManager:
    """Tests for the alert manager."""

    @pytest.mark.asyncio
    async def test_cooldown_suppression(self):
        """Alert should be suppressed within cooldown window."""
        manager = AlertManager(cooldown_minutes=60)
        model_id = uuid.uuid4()

        # First alert should go through
        results1 = await manager.process_monitoring_results(
            model_id=model_id,
            model_name="test-model",
            drift_results={"is_drifted": True, "drift_score": 0.25, "drifted_features": []},
        )
        assert len(results1) == 1

        # Second alert should be suppressed (within cooldown)
        results2 = await manager.process_monitoring_results(
            model_id=model_id,
            model_name="test-model",
            drift_results={"is_drifted": True, "drift_score": 0.30, "drifted_features": []},
        )
        assert len(results2) == 0

    @pytest.mark.asyncio
    async def test_no_alert_when_no_drift(self):
        """No alerts should trigger when everything is healthy."""
        manager = AlertManager()
        model_id = uuid.uuid4()

        results = await manager.process_monitoring_results(
            model_id=model_id,
            model_name="test-model",
            drift_results={"is_drifted": False, "drift_score": 0.05},
            performance_results={"is_degraded": False},
        )
        assert len(results) == 0
