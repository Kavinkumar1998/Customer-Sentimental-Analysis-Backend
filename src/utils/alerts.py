from pathlib import Path
import os
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
 
# Read secrets from the environment, never hard-code them
TOKEN = os.getenv("TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

API_URL = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
 
 
import threading

def _dispatch_alert(review):
    try:
        message = (
            "NEGATIVE REVIEW ALERT\n\n"
            f"{review}"
        )

        payload = {
            "chat_id": CHAT_ID,
            "text": message
        }

        response = requests.post(
            API_URL,
            data=payload,
            timeout=3
        )

        response.raise_for_status()
        return True
    except Exception as e:
        print(f"[Alert Warning] Failed to send Telegram alert: {e}")
        return False


def send_negative_alert(review):
    # Non-blocking async dispatch so web requests never stall
    thread = threading.Thread(target=_dispatch_alert, args=(review,), daemon=True)
    thread.start()
    return True
