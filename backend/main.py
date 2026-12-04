"""
RedLine Hyderabad - FastAPI application.

Run locally:
    uvicorn backend.main:app --reload --port 8000
Interactive docs:
    http://localhost:8000/docs

The frontend (plain HTML/CSS/JS + Leaflet + Plotly) is served from /frontend
at the site root, so the whole product is one process and one URL.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))           # so `backend.routers` resolves when run as a module
sys.path.insert(0, str(ROOT / "backend"))  # so `from db import ...` works inside routers
sys.path.insert(0, str(ROOT / "ml"))    # features.py / predict.py live here

# LightGBM's native library links against the GNU OpenMP runtime (libgomp.so.1),
# which slim base images and Vercel's runtime do not ship - importing lightgbm
# then dies with "OSError: libgomp.so.1: cannot open shared object file".
# vendor/libgomp.so.1 (conda-forge, built against glibc 2.17) is preloaded with
# RTLD_GLOBAL so the later dlopen of lib_lightgbm.so resolves it by soname.
_VENDOR_GOMP = ROOT / "vendor" / "libgomp.so.1"
if _VENDOR_GOMP.exists() and sys.platform.startswith("linux"):
    try:
        import ctypes
        ctypes.CDLL(str(_VENDOR_GOMP), mode=ctypes.RTLD_GLOBAL)
    except OSError as _exc:      # pragma: no cover - only on exotic platforms
        print(f"[boot] could not preload libgomp: {_exc}", flush=True)

# When launched as `uvicorn backend.main:app`, this file is module "backend.main".
# The routers lazily do `from main import get_predictor`, which would create a
# SECOND copy of the module (and a second set of models). Register the alias
# first so both names point at the same module object.
sys.modules.setdefault("main", sys.modules[__name__])

# --- serverless bootstrap (Vercel) -----------------------------------------
# Vercel has no writable disk except /tmp and a ~250 MB upload budget, so the
# 546 MB warehouse cannot ship. Build a 60-day warehouse once per instance
# (~21 s, ~152 MB) before anything imports the DB path.
# The seed runs IN-PROCESS: on Vercel the function runs from a uv virtualenv
# while sys.executable points at a bare system Python, so a subprocess would
# start without pandas. Failures are captured (never raised) so the app still
# imports and reports what went wrong at /api/boot.
BOOT_ERROR = ""
MIN_DB_BYTES = 20_000_000      # anything smaller is a truncated/empty warehouse


def _db_ok(p: Path) -> bool:
    try:
        return p.exists() and p.stat().st_size >= MIN_DB_BYTES
    except OSError:
        return False


def _run_seed(db: Path, days: int) -> None:
    """Execute database/seed.py's main() in this process (sys.argv is patched)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("redline_seed", ROOT / "database" / "seed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved, sys.argv = sys.argv, ["seed.py", "--db", str(db), "--days", str(days)]
    try:
        mod.main()
    finally:
        sys.argv = saved


if os.environ.get("VERCEL"):
    _db = Path(os.environ.get("REDLINE_DB") or "/tmp/redline.db")
    if not _db_ok(_db):
        for _sfx in ("", "-wal", "-shm"):
            Path(str(_db) + _sfx).unlink(missing_ok=True)
        # build into a scratch file and rename only when complete, so a seed that
        # is killed by the platform can never be mistaken for a finished warehouse
        _tmp = Path(str(_db) + ".building")
        _tmp.unlink(missing_ok=True)
        for _days in ("60", "40", "20"):
            print(f"[boot] seeding {_days}-day warehouse at {_db} ...", flush=True)
            try:
                _run_seed(_tmp, int(_days))
                if not _db_ok(_tmp):
                    raise RuntimeError(f"seed produced only {_tmp.stat().st_size} bytes")
                for _sfx in ("", "-wal", "-shm"):
                    _src = Path(str(_tmp) + _sfx)
                    if _src.exists():
                        _src.replace(str(_db) + _sfx)
                BOOT_ERROR = ""
                print(f"[boot] warehouse ready ({_db.stat().st_size / 1e6:.0f} MB)", flush=True)
                break
            except Exception:  # noqa: BLE001 - report, don't kill the app
                import traceback
                BOOT_ERROR = f"seed --days {_days} failed:\n{traceback.format_exc()[-1500:]}"
                print("[boot] " + BOOT_ERROR, flush=True)
                _tmp.unlink(missing_ok=True)
        else:
            print("[boot] ALL SEED ATTEMPTS FAILED", flush=True)
        import gc
        gc.collect()
    os.environ["REDLINE_DB"] = str(_db)

RECENT_ERRORS: list[dict] = []   # last few unhandled errors, for /api/boot
IMPORT_ERROR = ""
try:
    from routers import catalog, feedback, insights, predict  # noqa: E402
except Exception:  # noqa: BLE001 - surface the reason instead of dying at import
    import traceback
    IMPORT_ERROR = traceback.format_exc()
    print("[boot] ROUTER IMPORT FAILED\n" + IMPORT_ERROR, flush=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("redline")

app = FastAPI(
    title="RedLine Hyderabad API",
    description=(
        "Bus delay and crowd predictions for 14 TGSRTC routes in Hyderabad.\n\n"
        "**Data honesty:** routes, stops, coordinates and timetables are real (TGSRTC GTFS). "
        "Weather is real (Open-Meteo). Delay and crowd observations are **simulated** with a "
        "documented generative model, because TGSRTC does not publish them."
    ),
    version="1.0.0",
    contact={"name": "RedLine", "url": "https://github.com/"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor = None


def get_predictor():
    """Lazy singleton - loading 3 joblib models takes ~1s, not needed at import."""
    global _predictor
    if _predictor is None:
        from predict import Predictor
        log.info("loading models ...")
        _predictor = Predictor()
        log.info("models ready: %s", _predictor.version)
    return _predictor


@app.on_event("startup")
def warm_up() -> None:
    """Load models and prime the SHAP explainer in the background.

    The first explained prediction initialises SHAP (~10 s); doing it here
    means the first real user never pays that cost.
    """
    def _warm() -> None:
        try:
            predictor = get_predictor()
            row = predictor._conn.execute(
                "SELECT route_id, stop_id FROM route_stops LIMIT 1").fetchone()
            if row:
                import pandas as pd
                predictor.predict(row[0], row[1], pd.Timestamp.now().floor("min"),
                                  explain=True)
            log.info("SHAP explainer primed")
            from routers.insights import insights
            insights()  # fills the 30-min dashboard cache before the first visitor
            log.info("insights cache warmed")
        except Exception as exc:  # pragma: no cover - surfaced by /health instead
            log.error("model warm-up failed: %s", exc)

    threading.Thread(target=_warm, daemon=True).start()


# ---------------------------------------------------------------------------
# friendly errors
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    fields = [".".join(str(p) for p in e["loc"][1:]) or "body" for e in exc.errors()]
    return JSONResponse(status_code=422, content={
        "error": "invalid_input",
        "message": "Some fields need attention: " + ", ".join(fields),
        "details": exc.errors()[:5],
    })


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    import traceback
    RECENT_ERRORS.append({
        "path": request.url.path,
        "type": type(exc).__name__,
        "trace": traceback.format_exc()[-2500:],
    })
    del RECENT_ERRORS[:-5]
    return JSONResponse(status_code=500, content={
        "error": "server_error",
        "message": "Something went wrong on our side. Please try again in a moment.",
    })


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
if not IMPORT_ERROR:
    app.include_router(catalog.router, prefix="/api")
    app.include_router(predict.router, prefix="/api")
    app.include_router(feedback.router, prefix="/api")
    app.include_router(insights.router, prefix="/api")


@app.get("/api", include_in_schema=False)
def api_root():
    return {"name": "RedLine Hyderabad API", "docs": "/docs", "health": "/api/health"}


@app.get("/api/boot", include_in_schema=False)
def boot_status():
    """Diagnostics for the serverless cold start (empty on a normal machine)."""
    db = Path(os.environ.get("REDLINE_DB", ROOT / "data" / "redline.db"))
    probes = ["backend/routers/predict.py", "backend/db.py", "ml/predict.py",
              "ml/artifacts/meta.json", "data/processed/routes.csv",
              "data/processed/trip_logs.csv.gz", "data/processed/trip_logs.csv.xz",
              "data/raw/weather_hourly.csv", "database/seed.py", "frontend/index.html", "vendor/libgomp.so.1"]
    info = {
        "platform": "vercel" if os.environ.get("VERCEL") else "local",
        "db_path": str(db),
        "db_exists": db.exists(),
        "db_mb": round(db.stat().st_size / 1e6, 1) if db.exists() else 0,
        "seed_error": BOOT_ERROR,
        "import_error": IMPORT_ERROR,
        "files": {p: (ROOT / p).exists() for p in probes},
        "routes_loaded": len(app.routes),
        "recent_errors": RECENT_ERRORS,
        "cwd": os.getcwd(),
    }
    ok = db.exists() and not BOOT_ERROR and not IMPORT_ERROR
    return JSONResponse(info, status_code=200 if ok else 503)


# ---------------------------------------------------------------------------
# frontend (mounted last so /api/* wins)
# ---------------------------------------------------------------------------
FRONTEND = ROOT / "frontend"
if FRONTEND.exists():
    @app.middleware("http")
    async def no_stale_assets(request: Request, call_next):
        """Static files are edited between deploys: always revalidate so a
        browser never runs yesterday's JS against today's API."""
        response = await call_next(request)
        if not request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")
