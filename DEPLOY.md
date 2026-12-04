# Deploying RedLine on Render (permanent public URL)

This repo deploys as a single Docker web service. The 516 MB SQLite warehouse is **not**
committed — the image rebuilds it from `data/processed/trip_logs.csv.gz` (~31 MB) during
the build (~2 minutes). Trained models (`ml/artifacts/*.joblib`) are committed, so the
service starts in a few seconds.

What Render runs:

```
docker build .            # installs deps, seeds data/redline.db
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
health check: GET /api/health
```

---

## 1. Push the code to GitHub

From the project folder (the zip you downloaded unpacks to `redline/`):

```bash
cd redline
git init
git add .
git commit -m "RedLine: Hyderabad bus delay & crowd predictor"
git branch -M main
git remote add origin https://github.com/<you>/redline.git
git push -u origin main
```

`trip_logs.csv.gz` (~31 MB) and the model files (~17 MB) **must** be committed — they are
deliberately not ignored in `.gitignore`. Each file is well under GitHub's 100 MB limit.

> Don't want GitHub? Render also accepts a public Git repo (GitLab, Bitbucket) or you can
> run the same Dockerfile anywhere: `docker build -t redline . && docker run -p 8000:8000 redline`.

## 2. Create the service

**Blueprint route (one click):**

1. Render dashboard → **New +** → **Blueprint**.
2. Pick the `redline` repo. Render reads `render.yaml` and shows the `redline` web service.
3. Click **Apply**. First build takes ~8–12 minutes (pip install + warehouse seed).

**Manual route:** New + → Web Service → your repo → Runtime **Docker** →
Dockerfile path `./Dockerfile` → Health check path `/api/health` → Create.

## 3. Check it

```bash
curl https://redline-xxxx.onrender.com/api/health
# {"status":"ok","models":{"delay":true,"crowd":true,"quantiles":true},"db_rows":1981794}
```

Open `https://redline-xxxx.onrender.com/` for the app and `/docs` for Swagger.

## 4. Sizing notes

| Plan | RAM | Notes |
| --- | --- | --- |
| Free | 512 MB | Works, but the instance **sleeps after 15 min** and cold-starts in ~30 s. The build is the same. |
| Starter | 512 MB | Always on. Recommended minimum. |
| Standard | 2 GB | Comfortable headroom for SHAP + concurrent users. |

Memory at rest is roughly 250–350 MB (Python, pandas, scikit-learn, LightGBM, SHAP).
`--workers 1` is intentional: one process, one model copy, SQLite reads.

If a build fails at the seed step with a disk error, check that `data/processed/trip_logs.csv.gz`
was committed (`git ls-files data/processed`).

## 5. Optional: persist commuter reports across deploys

By default the warehouse lives inside the container, so reports survive until the next
deploy/restart. To keep them:

1. Add a **Disk** to the service (Render → your service → Disks): name `redline-data`,
   mount path `/var/data`, size 1 GB.
2. Set env var `REDLINE_DB=/var/data/redline.db`.
3. On first boot the app will copy the built warehouse there. (If you prefer to do it
   yourself: `cp /app/data/redline.db /var/data/` once via a shell.)

SQLite + one worker is fine at this scale; for multiple instances move to PostgreSQL.

## 6. Weekly retraining (optional)

Render cron job (paid feature) or GitHub Actions can run:

```bash
python ml/retrain.py --cron
```

It reads new `commuter_reports`, retrains, registers a new version and rewrites
`ml/artifacts/`. On a stateless Render service, commit the new artifacts or move them to
object storage (S3/R2) and download at boot.

## 7. Custom domain

Render → your service → Settings → Custom Domains → add `redline.yourdomain.com`, then
point the CNAME at the target Render shows. TLS is automatic.
