# RedLine — Hyderabad bus delay & crowd predictor

**Know before you go. Be at the stop when the bus is.**

**Live app:** https://red-line-eoka-eight.vercel.app  ·  **API docs:** https://red-line-eoka-eight.vercel.app/docs

RedLine predicts how late your TGSRTC bus will be (in minutes, with an 80% range) and how
crowded it will be (Empty / Moderate / Packed) for a specific route, stop and time — so you
can leave at the right minute and skip the crush.

Built for Hyderabad, with real TGSRTC GTFS routes, stops and timetables, real hourly weather
and the real Telangana holiday calendar. Delay and crowd *observations* are simulated,
because TGSRTC does not publish historical delay or occupancy data — this is labelled
everywhere in the app, API and documentation.

---

## Problem statement

Hyderabad's city buses run on published timetables, but commuters experience something else:
buses bunch at the morning peak, crawl through Mehdipatnam and Koti in the evening, and run
noticeably slower in the rain. Waiting at the wrong stop at the wrong time can cost 15–20
minutes, and the alternative (cabs) costs 10× more.

RedLine answers one question in under three clicks: **"If I go to stop X on route Y now,
how late will the bus be and how crowded will it be — and when should I actually leave?"**

---

## Features

| Page | What it does |
| --- | --- |
| **Home** | Route + stop search with typeahead; "Today at a glance": most delayed routes now, most crowded routes now, best time to leave in the next 3 h |
| **Result** | Huge delay number with an 80% prediction range and confidence; crowd bar with class probabilities; **Why?** — top-3 SHAP reasons in plain English; **Better alternative** — earlier/later departures scored on delay + crowd penalty; recent hourly history chart |
| **Route Explorer** | Leaflet dark map with the real GTFS route geometry and every stop; click a stop to jump straight to its prediction |
| **Insights** | Plotly dashboard: delay by hour, rain vs delay, worst routes, weekday × hour heatmap, crowd mix |
| **Report** | 10-second commuter report form (delay + crowd + note) that feeds the feedback loop |
| **How it works** | Model card with every trained version, the feedback-loop progress, real vs simulated data table, honest limitations |

The API also exposes `/docs` (Swagger), `/api/health`, `/api/predict`, `/api/best-time`,
`/api/history`, `/api/insights`, `/api/status`, `/api/weather`, `/api/events`, `/api/about`.

---

## Architecture

![Architecture](docs/architecture.png)

```
GTFS feed ─┐
Open-Meteo ─┼─► build_*.py ─► data/processed/*.csv ─► database/seed.py ─► data/redline.db (SQLite)
Holidays ──┘                                                        │
                       generate_trip_logs.py (simulated delay/crowd) ─┘
                                                                     │
                    ml/features.py ─► ml/train.py ─► ml/artifacts/*.joblib ─► ml/predict.py
                                                                     │            (SHAP, intervals)
                                       FastAPI (backend/) ◄──────────┘
                                            │
                                  frontend/ (HTML + CSS + vanilla JS)
```

The ERD is in [`docs/erd.png`](docs/erd.png) and the column-by-column data dictionary in
[`docs/data_dictionary.md`](docs/data_dictionary.md).

---

## Data sources and provenance

| Data | Source | Real or simulated |
| --- | --- | --- |
| Routes, stops, coordinates, route geometry | TGSRTC GTFS (Open Data Telangana feed, mirrored at `reclaimchennai/India_GTFS`) | **real** |
| Scheduled timetables | same GTFS `stop_times.txt` | **real** |
| Weather (rain, temperature) | Open-Meteo archive API (ERA5), hourly, 2026-05-01 → 2026-12-03 | **real** |
| Holidays, festivals, exams | Python `holidays` package (Telangana subdivision) + curated festival/exam calendar | **real** |
| Delay and crowd observations | documented generative model (`scripts/generate_trip_logs.py`), calibrated to Indian city-bus reliability | **simulated** |
| Commuter reports | submitted through the Report page | real, once submitted |

> Contains data provided by TGSRTC. Weather: Open-Meteo (CC-BY 4.0). Map tiles: © Esri,
> © OpenStreetMap contributors.

**Never presented as real:** every delay/crowd observation row carries `source = 'simulated'`,
and the UI footer, the About page and `/api/about` all say so.

---

## Model results

Chronological split — trained on **2026-05-01 → 2026-10-15**, tested on **2026-10-16 → 2026-12-03**
(447,468 held-out observations, never shuffled).

### Delay regression (minutes)

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| **LightGBM (selected)** | **2.863** | **5.361** | 0.246 |
| XGBoost | 2.867 | 5.360 | 0.246 |
| Random Forest | 2.981 | 5.433 | 0.226 |
| Linear Regression | 3.042 | 5.467 | 0.216 |

- **80% prediction interval:** empirical coverage **79.8%**, average width **7.9 min** (LightGBM quantile models at p10/p90).
- **Error analysis:** largest errors in the 17:00–19:00 peak and on rainy days — exactly where
  uncertainty is highest for a real commuter.

### Crowd classification (Empty / Moderate / Packed)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **LightGBM (selected)** | **89.3%** | **0.895** |
| XGBoost | 89.2% | 0.894 |
| Random Forest | 87.8% | 0.880 |
| Logistic Regression | 61.5% | 0.591 |

Full report with charts (model comparison, confusion matrix, SHAP importance, interval
calibration, error analysis) is in [`docs/model_report.md`](docs/model_report.md) and
[`docs/charts/`](docs/charts/).

### Explainability

SHAP TreeExplainer values are converted into plain-English reasons ("This route is usually slow
at this hour", "Position along the route", "Weekday traffic pattern") with magnitude in minutes.

### Feedback loop

`ml/retrain.py` ingests `commuter_reports` as labelled rows, retrains both models on the same
chronological split, registers a new version in `model_registry`, and compares it with the
previous version on the held-out window. `scripts/weekly_retrain.sh` runs it on a schedule.
The About page shows the from → to MAE and the number of reports used (with a "no regression"
wording if the change is within noise).

---

## Screenshots

| | |
| --- | --- |
| ![Home](docs/screenshots/home-desktop.png) | ![Result](docs/screenshots/result-desktop.png) |
| Home — search + today at a glance | Result — delay, range, crowd, SHAP reasons |
| ![Explorer](docs/screenshots/explorer-desktop.png) | ![Insights](docs/screenshots/insights-desktop.png) |
| Route explorer — real GTFS geometry | Insights — delay, rain, heatmap |
| ![Report](docs/screenshots/report-desktop.png) | ![About](docs/screenshots/about-desktop.png) |
| Report — 10-second feedback form | How it works — model card, limitations |

Mobile layouts are in `docs/screenshots/*-mobile.png` (390 px wide).

---

## Setup

Requirements: Python 3.12, ~2 GB disk for the warehouse.

```bash
git clone <repo> && cd redline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) rebuild data + warehouse from scratch (optional; data/redline.db is included)
bash scripts/run_pipeline.sh          # fetch GTFS, weather, events, logs, seed DB

# 2) train models (~10 min)
python ml/train.py && python ml/evaluate.py

# 3) run the app
uvicorn backend.main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000  ·  API docs at http://localhost:8000/docs
```

Docker:

```bash
docker compose up --build       # http://localhost:8000
```

### Deploy on Render (permanent public URL)

The repo ships a Render-ready image: `render.yaml` (blueprint) and a `Dockerfile` that
rebuilds the 516 MB SQLite warehouse from the committed `data/processed/trip_logs.csv.xz`
(~52 s) during the image build, so nothing large has to live in git. Step-by-step
instructions, sizing notes and how to keep commuter reports on a persistent disk are in
[`DEPLOY.md`](DEPLOY.md).

```bash
# one-time: push to GitHub, then Render -> New + -> Blueprint -> pick the repo
git push -u origin main
```

The service binds to `$PORT`, exposes `/api/health` for the health check, and uses
`REDLINE_DB` if you mount a Render disk at `/var/data`.

Tests:

```bash
python -m pytest -q tests       # 30 tests: pipeline integrity + API contracts
```

Weekly retraining (cron example):

```bash
0 3 * * 1 cd /srv/redline && bash scripts/weekly_retrain.sh >> logs/retrain.log 2>&1
```

---

## Folder structure

```
redline/
├── data/            raw GTFS + weather, processed CSVs, redline.db (SQLite, WAL)
├── database/        schema.sql, seed.py, erd.mmd
├── ml/              features.py, train.py, predict.py, evaluate.py, retrain.py, artifacts/
├── backend/         main.py, db.py, schemas.py, services.py, routers/
├── frontend/        index/result/explorer/insights/report/about.html, css/, js/
├── tests/           conftest.py, test_pipeline.py, test_api.py
├── scripts/         fetch_weather.py, build_static.py, build_events.py,
│                    generate_trip_logs.py, run_pipeline.sh, weekly_retrain.sh, shoot.py
└── docs/            erd.png, architecture.png, data_dictionary.md, model_report.md,
                     charts/, screenshots/
```

---

## Limitations

- **Delay and crowd data are simulated.** TGSRTC does not publish historical delay or
  occupancy. The models learn real patterns (peaks, rain, calendar) from a documented
  generator, not from measured buses. Predictions are indicative, not operational.
- **14 of 1,031 routes.** The GTFS feed covers Telangana; RedLine covers 14 Hyderabad
  corridors chosen for coverage of the main demand axes.
- **No live vehicle positions.** TGSRTC has no public GTFS-Realtime feed, so lag features use
  the latest stored observations.
- **Single service pattern.** The feed publishes one all-week timetable, so weekday/weekend
  differences are modelled on the demand side.
- **Crowd thresholds** (Empty < 35, Moderate 35–70, Packed > 70 on a 0–100 index) are
  assumptions, not official TGSRTC load factors.
- Delay R² is modest (0.25) because a large part of bus delay is genuinely random; the MAE of
  ~2.9 min and the calibrated interval are the more useful numbers for a commuter.

---

## Future work

- Ingest real GTFS-Realtime (when TGSRTC publishes it) and replace the lag features with live
  vehicle positions.
- Crowd sensing from APC (automatic passenger counting) data or anonymised Wi-Fi association
  counts at stops.
- Expand to all 1,031 routes and add transfer planning ("route A + route B" itineraries).
- Serve the warehouse from PostgreSQL/TimescaleDB and cache model inference with Redis for
  multi-worker deployments.
- Per-user personalisation (favourite stops, leave-by reminders) with a push channel.
- Model monitoring: drift detection on delay distribution and scheduled retraining with
  automatic rollback when the held-out MAE degrades.

---

## Credits

- Bus data: TGSRTC open GTFS via Open Data Telangana (mirror: `reclaimchennai/India_GTFS`).
- Weather: [Open-Meteo](https://open-meteo.com/) ERA5 archive.
- Map tiles: Esri World Dark Gray Canvas, © OpenStreetMap contributors.
- Charts: Plotly.js · Map: Leaflet 1.9.4 · Fonts: Inter, Poppins.
