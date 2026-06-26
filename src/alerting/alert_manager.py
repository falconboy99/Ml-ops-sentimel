"""
MLOps Sentinel — Alert Manager.

Central alert dispatcher that evaluates alert rules, routes to channels
(Slack, Email), logs to database, and implements deduplication.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from src.alerting.alert_rules import AlertRule, evaluate_rules
from src.common.constants import AlertChannel, AlertSeverity, AlertStatus, AlertType
from src.common.logger import get_logger
from src.common.metrics import ALERTS_ACTIVE, ALERTS_TRIGGERED

logger = get_logger(__name__)


class AlertManager:
    """Central alert dispatcher with cooldown and deduplication."""

    def __init__(
        self,
        slack_enabled: bool = False,
        email_enabled: bool = False,
        cooldown_minutes: int = 60,
    ) -> None:
        self.slack_enabled = slack_enabled
        self.email_enabled = email_enabled
        self.cooldown_minutes = cooldown_minutes
        self._recent_alerts: dict[str, datetime] = {}

    async def process_monitoring_results(
        self,
        model_id: uuid.UUID,
        model_name: str,
        drift_results: dict[str, Any] | None = None,
        performance_results: dict[str, Any] | None = None,
        quality_results: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Process monitoring results and trigger alerts if needed.

        Args:
            model_id: UUID of the monitored model.
            model_name: Model name for alert messages.
            drift_results: Data drift detection results.
            performance_results: Performance monitoring results.
            quality_results: Data quality results.

        Returns:
            List of triggered alert details.
        """
        triggered_alerts = []

        # Check drift alerts
        if drift_results and drift_results.get("is_drifted"):
            alert = await self._trigger_alert(
                model_id=model_id,
                model_name=model_name,
                alert_type=AlertType.DRIFT,
                severity=AlertSeverity.WARNING,
                message=(
                    f"🔴 Data Drift Detected for model '{model_name}'\n"
                    f"Drift Score: {drift_results.get('drift_score', 0):.4f}\n"
                    f"Drifted Features: {drift_results.get('drifted_features', [])}"
                ),
                details=drift_results,
            )
            if alert:
                triggered_alerts.append(alert)

        # Check performance alerts
        if performance_results and performance_results.get("is_degraded"):
            degraded_metrics = {
                k: v for k, v in performance_results.get("metrics", {}).items()
                if v.get("is_degraded")
            }
            alert = await self._trigger_alert(
                model_id=model_id,
                model_name=model_name,
                alert_type=AlertType.PERFORMANCE,
                severity=AlertSeverity.CRITICAL,
                message=(
                    f"🚨 Performance Degradation for model '{model_name}'\n"
                    f"Degraded Metrics: {list(degraded_metrics.keys())}"
                ),
                details=performance_results,
            )
            if alert:
                triggered_alerts.append(alert)

        # Check data quality alerts
        if quality_results and quality_results.get("n_critical", 0) > 0:
            alert = await self._trigger_alert(
                model_id=model_id,
                model_name=model_name,
                alert_type=AlertType.DATA_QUALITY,
                severity=AlertSeverity.WARNING,
                message=(
                    f"⚠️ Data Quality Issues for model '{model_name}'\n"
                    f"Issues Found: {quality_results.get('n_issues', 0)}\n"
                    f"Critical: {quality_results.get('n_critical', 0)}"
                ),
                details=quality_results,
            )
            if alert:
                triggered_alerts.append(alert)

        return triggered_alerts

    async def _trigger_alert(
        self,
        model_id: uuid.UUID,
        model_name: str,
        alert_type: AlertType,
        severity: AlertSeverity,
        message: str,
        details: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Trigger an alert with cooldown checking.

        Returns None if alert is suppressed by cooldown.
        """
        cooldown_key = f"{model_id}:{alert_type}"

        # Check cooldown
        if cooldown_key in self._recent_alerts:
            last_triggered = self._recent_alerts[cooldown_key]
            if datetime.utcnow() - last_triggered < timedelta(minutes=self.cooldown_minutes):
                logger.debug(
                    "alert_suppressed_by_cooldown",
                    alert_type=alert_type,
                    model_name=model_name,
                )
                return None

        # Record alert time
        self._recent_alerts[cooldown_key] = datetime.utcnow()

        # Determine channel
        channel = AlertChannel.BOTH if self.slack_enabled and self.email_enabled else (
            AlertChannel.SLACK if self.slack_enabled else AlertChannel.EMAIL
        )

        # Send to channels
        if self.slack_enabled:
            try:
                from src.alerting.slack_notifier import send_slack_alert
                await send_slack_alert(message, severity)
            except Exception as e:
                logger.error("slack_alert_failed", error=str(e))

        if self.email_enabled:
            try:
                from src.alerting.email_notifier import send_email_alert
                await send_email_alert(
                    subject=f"[{severity.upper()}] MLOps Sentinel Alert: {alert_type}",
                    body=message,
                )
            except Exception as e:
                logger.error("email_alert_failed", error=str(e))

        # Update Prometheus
        ALERTS_TRIGGERED.labels(
            alert_type=alert_type,
            severity=severity,
            channel=channel,
        ).inc()

        alert_data = {
            "id": str(uuid.uuid4()),
            "model_id": str(model_id),
            "alert_type": alert_type,
            "severity": severity,
            "channel": channel,
            "status": AlertStatus.TRIGGERED,
            "message": message,
            "details": details,
            "triggered_at": datetime.utcnow().isoformat(),
        }

        logger.info(
            "alert_triggered",
            alert_type=alert_type,
            severity=severity,
            model_name=model_name,
        )

        return alert_data
