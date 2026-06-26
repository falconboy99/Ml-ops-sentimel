"""
MLOps Sentinel — Email Notifier.

Sends alert emails via SMTP with HTML templates.
"""

from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from src.common.logger import get_logger

logger = get_logger(__name__)


async def send_email_alert(
    subject: str,
    body: str,
    to_email: str | None = None,
    from_email: str | None = None,
) -> bool:
    """Send an alert email via SMTP.

    Args:
        subject: Email subject line.
        body: Alert message body.
        to_email: Recipient (reads from env if not provided).
        from_email: Sender (reads from env if not provided).

    Returns:
        True if successfully sent.
    """
    smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_username = os.environ.get("SMTP_USERNAME", "")
    smtp_password = os.environ.get("SMTP_PASSWORD", "")
    sender = from_email or os.environ.get("EMAIL_FROM", "")
    recipient = to_email or os.environ.get("EMAIL_TO", "")

    if not all([smtp_username, smtp_password, sender, recipient]):
        logger.warning("email_not_configured")
        return False

    html_body = f"""
    <html>
    <head>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
            .container {{ max-width: 600px; margin: 0 auto; background: #ffffff; border-radius: 8px;
                         box-shadow: 0 2px 8px rgba(0,0,0,0.1); overflow: hidden; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                       padding: 24px; color: white; }}
            .header h1 {{ margin: 0; font-size: 22px; }}
            .header p {{ margin: 4px 0 0; opacity: 0.9; font-size: 14px; }}
            .content {{ padding: 24px; }}
            .alert-body {{ background: #f8f9fa; border-left: 4px solid #ff6b6b;
                          padding: 16px; border-radius: 4px; margin: 16px 0;
                          white-space: pre-wrap; font-family: monospace; font-size: 13px; }}
            .footer {{ padding: 16px 24px; background: #f8f9fa; font-size: 12px; color: #666;
                       text-align: center; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🔔 MLOps Sentinel Alert</h1>
                <p>{subject}</p>
            </div>
            <div class="content">
                <div class="alert-body">{body}</div>
            </div>
            <div class="footer">
                MLOps Sentinel — Real-Time ML Model Monitoring Platform
            </div>
        </div>
    </body>
    </html>
    """

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = recipient
        msg.attach(MIMEText(body, "plain"))
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_username, smtp_password)
            server.sendmail(sender, [recipient], msg.as_string())

        logger.info("email_alert_sent", to=recipient, subject=subject)
        return True

    except Exception as e:
        logger.error("email_alert_failed", error=str(e))
        return False
