#!/usr/bin/env bash
# Weekly feedback-loop job. Add to crontab, e.g. every Sunday 03:00 IST:
#   0 3 * * 0  /path/to/redline/scripts/weekly_retrain.sh >> /var/log/redline-retrain.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python3}"

echo "[$(date -Is)] retraining with commuter reports"
$PY ml/retrain.py --cron
echo "[$(date -Is)] done"
