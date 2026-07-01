"""
Alert service for FarmaVida.

Sends email notifications via Azure Communication Services
when monitoring thresholds are breached.
"""
import os
import json
import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import List, Dict
from datetime import datetime

logger = logging.getLogger(__name__)

# Configuration
ALERT_EMAIL_TO = os.environ.get("ALERT_EMAIL_TO", "ferrazmichel@gmail.com")
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")  # Will use Azure Communication Services
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")

# Azure Communication Services (alternative)
AZURE_COMM_ENDPOINT = os.environ.get("AZURE_COMM_ENDPOINT", "")
AZURE_COMM_KEY = os.environ.get("AZURE_COMM_KEY", "")
AZURE_COMM_SENDER = os.environ.get("AZURE_COMM_SENDER", "DoNotReply@farmavida.azurecomm.net")


def send_alert_email(alerts: List[Dict], sim_day: int) -> bool:
    """
    Send alert email with monitoring results.
    Tries Azure Communication Services first, falls back to SMTP.
    """
    if not alerts:
        return False

    subject = _build_subject(alerts, sim_day)
    html_body = _build_html_body(alerts, sim_day)

    # Try Azure Communication Services
    if AZURE_COMM_ENDPOINT and AZURE_COMM_KEY:
        return _send_via_azure_comm(subject, html_body)

    # Fallback to SMTP
    if SMTP_USER and SMTP_PASSWORD:
        return _send_via_smtp(subject, html_body)

    # Log alert if no email configured
    logger.warning(f"No email service configured. Alerts for day {sim_day}:")
    for alert in alerts:
        logger.warning(f"  [{alert['severity']}] {alert['message']}")
    return False


def _build_subject(alerts: List[Dict], sim_day: int) -> str:
    """Build email subject line."""
    critical = sum(1 for a in alerts if a.get("severity") == "critical")
    warning = sum(1 for a in alerts if a.get("severity") == "warning")

    if critical > 0:
        return f"🚨 FarmaVida CRITICAL Alert - Day {sim_day} ({critical} critical, {warning} warnings)"
    return f"⚠️ FarmaVida Warning - Day {sim_day} ({warning} warnings)"


def _build_html_body(alerts: List[Dict], sim_day: int) -> str:
    """Build HTML email body with alert details."""
    critical_alerts = [a for a in alerts if a.get("severity") == "critical"]
    warning_alerts = [a for a in alerts if a.get("severity") == "warning"]

    html = f"""
    <html>
    <head>
        <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 20px; }}
            .header {{ background: #1a5632; color: white; padding: 20px; border-radius: 8px; }}
            .alert-box {{ border: 1px solid #ddd; border-radius: 8px; padding: 15px; margin: 10px 0; }}
            .critical {{ border-left: 4px solid #dc3545; background: #fff5f5; }}
            .warning {{ border-left: 4px solid #ffc107; background: #fffbf0; }}
            .metric {{ font-family: monospace; background: #f0f0f0; padding: 2px 6px; border-radius: 3px; }}
            .footer {{ margin-top: 20px; padding-top: 15px; border-top: 1px solid #eee; color: #666; font-size: 12px; }}
            .action {{ background: #1a5632; color: white; padding: 10px 20px; border-radius: 5px; text-decoration: none; display: inline-block; margin-top: 10px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h2>🏥 FarmaVida Recommendation System</h2>
            <p>Monitoring Alert - Simulation Day {sim_day}</p>
            <p style="font-size: 12px; opacity: 0.8;">Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
        </div>

        <h3>Summary</h3>
        <ul>
            <li>🚨 Critical alerts: <strong>{len(critical_alerts)}</strong></li>
            <li>⚠️ Warnings: <strong>{len(warning_alerts)}</strong></li>
        </ul>
    """

    if critical_alerts:
        html += "<h3>🚨 Critical Alerts</h3>"
        for alert in critical_alerts:
            html += f"""
            <div class="alert-box critical">
                <strong>{alert.get('alert_type', 'alert')}</strong>
                <p>{alert['message']}</p>
            </div>
            """

    if warning_alerts:
        html += "<h3>⚠️ Warnings</h3>"
        for alert in warning_alerts:
            html += f"""
            <div class="alert-box warning">
                <strong>{alert.get('alert_type', 'alert')}</strong>
                <p>{alert['message']}</p>
            </div>
            """

    # Add action recommendation
    has_retrain_trigger = any(a.get("alert_type") == "retrain_trigger" for a in alerts)
    if has_retrain_trigger:
        html += """
        <h3>🔄 Recommended Action</h3>
        <div class="alert-box critical">
            <strong>Model Retraining Triggered</strong>
            <p>Multiple drift signals detected. The system will automatically retrain the model
            and run shadow scoring to validate improvements before promotion.</p>
            <p>Monitor progress in MLflow:</p>
            <a class="action" href="https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io">
                Open MLflow Dashboard →
            </a>
        </div>
        """

    html += f"""
        <div class="footer">
            <p>📊 <a href="https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io">MLflow Dashboard</a>
            | 🌐 <a href="https://farmavida-api.politetree-367e02b0.eastus2.azurecontainerapps.io">FarmaVida Site</a></p>
            <p>This is an automated alert from the FarmaVida ML Monitoring System.</p>
            <p>Simulation day {sim_day} corresponds to {sim_day * 15} minutes of real time.</p>
        </div>
    </body>
    </html>
    """
    return html


def _send_via_azure_comm(subject: str, html_body: str) -> bool:
    """Send email via Azure Communication Services."""
    try:
        from azure.communication.email import EmailClient

        client = EmailClient.from_connection_string(
            f"endpoint={AZURE_COMM_ENDPOINT};accesskey={AZURE_COMM_KEY}"
        )

        message = {
            "senderAddress": AZURE_COMM_SENDER,
            "recipients": {
                "to": [{"address": ALERT_EMAIL_TO}]
            },
            "content": {
                "subject": subject,
                "html": html_body,
            }
        }

        poller = client.begin_send(message)
        result = poller.result()
        logger.info(f"Email sent via Azure Communication Services: {result.message_id}")
        return True
    except Exception as e:
        logger.error(f"Failed to send via Azure Communication Services: {e}")
        return False


def _send_via_smtp(subject: str, html_body: str) -> bool:
    """Send email via SMTP (fallback)."""
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = SMTP_USER
        msg["To"] = ALERT_EMAIL_TO
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(SMTP_USER, ALERT_EMAIL_TO, msg.as_string())

        logger.info(f"Email sent via SMTP to {ALERT_EMAIL_TO}")
        return True
    except Exception as e:
        logger.error(f"Failed to send via SMTP: {e}")
        return False
