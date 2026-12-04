# RedLine Hyderabad - production image (Render / any Docker host)
#
# The 516 MB SQLite warehouse is NOT shipped in the repo. The compressed
# observation log (data/processed/trip_logs.csv.gz, ~31 MB) and the static
# CSVs are, and `database/seed.py` rebuilds the identical warehouse during
# the image build (~2 minutes). Models in ml/artifacts/ are committed.

FROM python:3.12-slim

# libgomp is required by LightGBM/XGBoost at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# application code
COPY backend ./backend
COPY ml ./ml
COPY frontend ./frontend
COPY database ./database
COPY scripts ./scripts
COPY tests ./tests
COPY README.md DEPLOY.md ./

# data needed to rebuild the warehouse (no raw GTFS, no .db)
COPY data/processed ./data/processed
COPY data/raw/weather_hourly.csv ./data/raw/weather_hourly.csv

# build the warehouse once, at image build time
RUN python database/seed.py && ls -lh data/redline.db

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS "http://localhost:${PORT}/api/health" || exit 1

# Render injects $PORT; fall back to 8000 locally
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
