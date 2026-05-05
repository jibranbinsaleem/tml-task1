import sys
import requests
from pathlib import Path
import os
api_key = os.getenv("API_KEY")
print(api_key)
# ── config ────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
OUTPUT_CSV = BASE / "submission.csv"
BASE_URL   = "http://34.63.153.158"   # DO NOT CHANGE
API_KEY    = "2204ff1285794c2c680f6d968820b9ff"  
TASK_ID    = "01-mia"                 # DO NOT CHANGE

# ── submit ────────────────────────────────────────────────────────────────────
def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

if not OUTPUT_CSV.exists():
    die(f"File not found: {OUTPUT_CSV}")

print(f"Submitting {OUTPUT_CSV} ...")

try:
    with open(OUTPUT_CSV, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (OUTPUT_CSV.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    resp.raise_for_status()

    print("Successfully submitted.")
    print("Server response:", body)
    submission_id = body.get("submission_id")
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)