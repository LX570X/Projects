#!/usr/bin/env python3
"""Workflow step: push phone alerts for advisor/data/alerts.json under the
ADVISOR.md push policy (venue alerts + all-clear, stop/target hits on CONFIRMED
holdings only). Channels come from the NTFY_TOPIC / TELEGRAM_BOT_TOKEN +
TELEGRAM_CHAT_ID secrets; with none set nothing is sent. Always exits 0.

    python advisor/run_notify.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"


def main():
    try:
        import notify
    except Exception as e:  # noqa: BLE001
        print(f"[run_notify] notify module unavailable: {type(e).__name__}: {e}")
        return 0
    try:
        if callable(getattr(notify, "main", None)):
            # reads data/alerts.json, the venue status from data/signals.json and
            # confirmed holdings from data/portfolio.json
            notify.main()
        else:
            alerts = json.loads((DATA_DIR / "alerts.json").read_text(encoding="utf-8"))
            sent = notify.process_alerts(alerts, DATA_DIR / "alert_state.json", None)
            print(f"[run_notify] {len(sent or [])} sent")
    except Exception as e:  # noqa: BLE001 - never fail the workflow over a push
        print(f"[run_notify] error: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
