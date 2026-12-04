# Deploying RedLine

Two supported hosts. **Render (Docker)** is the recommended one: it runs the real
546 MB warehouse and keeps commuter reports. **Vercel (serverless)** is a lighter
option with a 60-day warehouse streamed into `/tmp` on cold start.

The live Vercel deployment is https://red-line-eoka-eight.vercel.app.

---

## A. Render (Docker) — recommended, permanent URL

This repo deploys as a single Docker web service. The 516 MB SQLite warehouse is **not**
committed — the image rebuilds it from `data/processed/trip_logs.csv.xz` (~22 MB) during
the build (~55 s). Trained models (`ml/artifacts/*.joblib`) are committed, so the
service starts in a few seconds.

```
docker build .            # installs deps, seeds data/redline.db
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
health check: GET /api/health
```

### 1. Push the code to GitHub

```bash
git init
git add .
git commit -m "RedLine: Hyderabad bus delay & crowd predictor"
git branch -M main
git remote add origin https://github.com/<you>/redline.git
git push -u origin main
```

`data/processed/trip_logs.csv.xz` (~22 MB) and the model files (~17 MB) **must** be
committed — they are deliberately not ignored in `.gitignore`. Each file is well under
GitHub's 100 MB limit (and under the 25 MB web-upload limit, if you upload in the browser).

### 2. Create the service

**Blueprint route (one click):**

1. Render dashboard → **New +** → **Blueprint**.
2. Pick the `redline` repo. Render reads `render.yaml` and shows the `redline` web service.
3. Choose the instance type (**free** sleeps after 15 min; **starter** is always on), click **Apply**.
   First build takes ~8–12 minutes (pip install + warehouse seed).

**Manual route:** New + → Web Service → your repo → Runtime **Docker** →
Dockerfile path `./Dockerfile` → Health check path `/api/health` → Create.

### 3. Check it

```bash
curl https://redline-xxxx.onrender.com/api/health
# {"status":"ok","models":{"delay":true,"crowd":true,"quantiles":true},"db_rows":1981794}
```

Open `https://redline-xxxx.onrender.com/` for the app and `/docs` for Swagger.

### 4. Sizing notes

| Plan | RAM | Notes |
| --- | --- | --- |
| Free | 512 MB | Works, but the instance **sleeps after 15 min** and cold-starts in ~30 s. |
| Starter | 512 MB | Always on. Recommended minimum. |
| Standard | 2 GB | Comfortable headroom for SHAP + concurrent users. |

Memory at rest is roughly 250–350 MB. `--workers 1` is intentional: one process, one
model copy, SQLite reads.

### 5. Persist commuter reports across deploys

1. Add a **Disk** to the service (Render → your service → Disks): name `redline-data`,
   mount path `/var/data`, size 1 GB.
2. Set env var `REDLINE_DB=/var/data/redline.db`.
3. On first boot, copy the built warehouse there:
   `cp /app/data/redline.db /var/data/` (Render shell), or let `seed.py` create it with
   `python database/seed.py --db /var/data/redline.db`.

SQLite + one worker is fine at this scale; for multiple instances move to PostgreSQL.

### 6. Weekly retraining (optional)

Render cron job (paid feature) or GitHub Actions:

```bash
python ml/retrain.py --cron
```

It reads new `commuter_reports`, retrains, registers a new version and rewrites
`ml/artifacts/`. On a stateless service, commit the new artifacts or move them to object
storage and download at boot.

### 7. Custom domain

Render → your service → Settings → Custom Domains → add `redline.yourdomain.com`, point
the CNAME at the target Render shows. TLS is automatic.

---

## B. Vercel (serverless) — 60-day warehouse in /tmp

Vercel has no writable disk outside `/tmp`, a 250 MB function bundle limit and a
per-invocation time limit, so the app adapts instead of shipping the full warehouse:

- `pyproject.toml` declares `[tool.vercel] entrypoint = "backend.main:app"`, which is how
  Vercel's built-in FastAPI preset finds the app (it will not guess).
- `vercel.json` sets the function's `maxDuration: 60`, `memory: 1024` and an
  `includeFiles` glob that bundles `backend/`, `ml/`, `frontend/`, `data/`, `scripts/`,
  `database/`.
- `backend/main.py` sees `VERCEL=1` and, on cold start, runs
  `python database/seed.py --db /tmp/redline.db.building --days 60` — a **152 MB,
  547,920-row** warehouse built in ~21 s and renamed into place only when complete, so an
  interrupted seed can never be mistaken for a finished one. The log is read in 250k-row
  chunks (peak RSS ~260 MB) because loading all 1.98M rows would hit the 1 GB function cap.
- Function config: `maxDuration: 60`, `memory: 1024`, `includeFiles` glob.

### Function size budget (500 MB)

Vercel caps a single function at **500 MB including its dependencies**. The first
attempt bundled 622.99 MB and was rejected with `LAMBDA_SIZE_EXCEEDED`, because
`pyproject.toml` listed the *training* dependencies too — xgboost alone pulls
~290 MB of NVIDIA CUDA libraries, and scikit-learn adds ~140 MB with scipy.

`pyproject.toml` therefore lists **runtime dependencies only** (fastapi, pydantic,
pandas, numpy, lightgbm, shap, joblib, holidays, requests) for a ~400 MB bundle.
Training packages stay in `requirements.txt`, which is what the Docker/Render build
uses. If the bundle ever creeps back over the line, drop `shap` next — it drags in
scipy, scikit-learn and numba (~200 MB) and only powers the explanation panel.

### Steps

1. Push this repo to GitHub (same as above).
2. Vercel → **Add New → Project → Import** the repo. Leave the framework preset on
   **auto-detect** — Vercel will pick **FastAPI** and read the entrypoint from
   `pyproject.toml`. Do not set it to "Other"; that would build the repo as static files.
3. Deploy. Build takes ~2 minutes; the first request then takes ~30 s while the
   warehouse is seeded, and is fast afterwards.

### What to expect (and the trade-offs)

| | Render | Vercel |
| --- | --- | --- |
| Warehouse | full, 217 days, 1.98M rows | last 60 days, 548k rows |
| Cold start | ~5 s (models only) | ~30 s (seed + models) |
| Insights page | full period | last 60 days |
| Commuter reports | persist on disk | **lost on every cold start** |
| Cost | free tier sleeps | free tier is generous |

If you need reports to persist on Vercel, point `REDLINE_DB` at a hosted database
(Neon/Supabase Postgres) and swap `backend/db.py` — that is a real refactor, not a
config change.

### Common Vercel errors

- `FASTAPI_ENTRYPOINT_NOT_FOUND` — `pyproject.toml` with `[tool.vercel]` is missing from
  the commit Vercel built. Check the deployment's commit SHA against `git log -1` and
  redeploy with **Clear build cache** enabled.
- `FUNCTION_INVOCATION_TIMEOUT` on the first request — the seed exceeded 60 s. Lower the
  window: lower the first `--days` value in `backend/main.py`, or raise the plan's max duration.
- `Killed` / `FUNCTION_INVOCATION_FAILED` on the first request — the seed exceeded memory
  or time. The bootstrap already retries at 40 and 20 days; if it still dies, check
  `/api/boot` (it reports `seed_error` and whether `data/` shipped).
