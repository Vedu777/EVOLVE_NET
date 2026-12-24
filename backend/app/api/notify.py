"""Optional finished-run email. Off unless EVOLVE_SMTP_HOST and EVOLVE_SMTP_FROM are set."""
import logging
import os
import smtplib
from email.message import EmailMessage

logger=logging.getLogger(__name__)


def email_enabled():
    return bool(os.getenv("EVOLVE_SMTP_HOST") and os.getenv("EVOLVE_SMTP_FROM"))


def send_run_email(recipient,experiment_name,status):
    """Never raises: a mail problem must not affect a run. Credentials are not logged."""
    if not recipient or not email_enabled():return False
    message=EmailMessage()
    message["From"]=os.getenv("EVOLVE_SMTP_FROM");message["To"]=recipient
    message["Subject"]=f"EVOLVE-NET run {status}: {' '.join(experiment_name.split())[:120]}"
    message.set_content(f"Your experiment finished with status: {status}. Open EVOLVE-NET to see the details.")
    try:
        with smtplib.SMTP(os.getenv("EVOLVE_SMTP_HOST"),int(os.getenv("EVOLVE_SMTP_PORT") or 587),timeout=15) as server:
            if (os.getenv("EVOLVE_SMTP_STARTTLS") or "1")!="0":server.starttls()
            user=os.getenv("EVOLVE_SMTP_USER")
            if user:server.login(user,os.getenv("EVOLVE_SMTP_PASSWORD",""))
            server.send_message(message)
        return True
    except Exception as exc:
        logger.warning("Run notification email was not sent: %s",type(exc).__name__)
        return False
