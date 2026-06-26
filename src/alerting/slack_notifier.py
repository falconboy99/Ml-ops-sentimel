"""
MLOps Sentinel — Slack Notifier.

Sends alerts to Slack via webhook with rich message formatting.
"""

from __future__ import annotations

import os

import httpx

from src.common.constants import AlertSeverity
from src.common.logger import get_logger

logger = get_logger(__name__)

SEVERITY_COLORS = {
    AlertSeverity.CRITICAL: "#FF0000",
    AlertSeverity.WARNING: "#FFA500",
    AlertSeverity.INFO: "#36A2EB",
}

SEVERITY_EMOJI = {
    AlertSeverity.CRITICAL: "🚨",
    AlertSeverity.WARNING: "⚠️",
    AlertSeverity.INFO: "ℹ️",
}


async def send_slack_alert(
    message: str,
    severity: AlertSeverity | str = AlertSeverity.WARNING,
    webhook_url: str | None = None,
    channel: str | None = None,
) -> bool:
    """Send an alert to Slack via webhook.

    Args:
        message: Alert message text.
        severity: Alert severity for color-coding.
        webhook_url: Slack webhook URL (reads from env if not provided).
        channel: Slack channel override.

    Returns:
        True if successfully sent.
    """
    url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL", "")
    if not url:
        logger.warning("slack_webhook_not_configured")
        return False

    severity_str = severity if isinstance(severity, str) else severity.value
    color = SEVERITY_COLORS.get(severity_str, "#808080")  # type: ignore[arg-type]
    emoji = SEVERITY_EMOJI.get(severity_str, "📢")  # type: ignore[arg-type]

    payload = {
        "channel": channel or os.environ.get("SLACK_CHANNEL", "#mlops-alerts"),
        "username": "MLOps Sentinel",
        "icon_emoji": ":robot_face:",
        "attachments": [
            {
                "color": color,
                "title": f"{emoji} MLOps Sentinel Alert",
                "text": message,
                "footer": "MLOps Sentinel Monitoring Platform",
                "ts": None,
                "fields": [
                    {
                        "title": "Severity",
                        "value": severity_str.upper(),
                        "short": True,
                    },
                    {
                        "title": "Platform",
                        "value": "MLOps Sentinel",
                        "short": True,
                    },
                ],
            }
        ],
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json=payload, timeout=10.0)
            response.raise_for_status()

        logger.info("slack_alert_sent", severity=severity_str)
        return True

    except Exception as e:
        logger.error("slack_alert_failed", error=str(e))
        return False
