#!/usr/bin/env bash
# Rebuild RedLine end-to-end from the raw sources.
#   ./scripts/run_pipeline.sh            # data -> database -> models -> report
#   ./scripts/run_pipeline.sh data       # stop after the warehouse
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
STAGE="${1:-all}"

echo "== 1/5 weather (real, Open-Meteo) =="
$PY scripts/fetch_weather.py

echo "== 2/5 static transit tables (real, TGSRTC GTFS) =="
$PY scripts/build_static.py

echo "== 3/5 events calendar =="
$PY scripts/build_events.py

echo "== 4/5 trip logs (simulated delay + crowd) =="
$PY scripts/generate_trip_logs.py --save

echo "== 5/5 warehouse =="
$PY database/seed.py

if [ "$STAGE" = "data" ]; then echo "Done (data only)."; exit 0; fi

echo "== models =="
(cd ml && $PY train.py && $PY evaluate.py)

echo "== tests =="
$PY -m pytest -q tests || true

echo "All done. Start the app with: uvicorn backend.main:app --port 8000"
