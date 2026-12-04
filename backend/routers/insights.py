"""/insights dashboard data and system endpoints (/health, /status, /about, /weather)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import APIRouter

from db import get_conn
from services import day_context, status_snapshot, weather_now

router = APIRouter(tags=["insights"])
ROOT = Path(__file__).resolve().parents[2]


_insights_cache: dict = {"ts": 0.0, "data": None}
INSIGHTS_TTL = 30 * 60  # the warehouse only changes on retrain, so 30 min is plenty


@router.get("/insights", summary="Everything the dashboard needs in one call")
def insights():
    if _insights_cache["data"] and time.time() - _insights_cache["ts"] < INSIGHTS_TTL:
        return _insights_cache["data"]
    conn = get_conn()
    by_hour = [dict(r) for r in conn.execute("SELECT * FROM v_delay_by_hour ORDER BY hour")]
    by_weather = [dict(r) for r in conn.execute("SELECT * FROM v_delay_by_weather")]
    route_stats = [dict(r) for r in conn.execute(
        "SELECT * FROM v_route_stats ORDER BY avg_delay DESC")]
    heatmap = [dict(r) for r in conn.execute("SELECT * FROM v_weekly_heatmap ORDER BY dow, hour")]
    kpi = dict(conn.execute("""
        SELECT COUNT(*) AS observations,
               ROUND(AVG(delay_min), 2) AS avg_delay,
               ROUND(AVG(CASE WHEN delay_min <= 2 THEN 1.0 ELSE 0 END) * 100, 1) AS on_time_pct,
               ROUND(AVG(CASE WHEN crowd_level = 'Packed' THEN 1.0 ELSE 0 END) * 100, 1) AS packed_pct,
               MIN(date) AS first_day, MAX(date) AS last_day
        FROM trip_logs
    """).fetchone())
    crowd_mix = {r["crowd_level"]: r["n"] for r in conn.execute(
        "SELECT crowd_level, COUNT(*) n FROM trip_logs GROUP BY crowd_level")}
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_dow = [dict(r) for r in conn.execute(
        "SELECT dow, ROUND(AVG(delay_min),2) avg_delay, ROUND(AVG(crowd_score),1) avg_crowd "
        "FROM trip_logs GROUP BY dow ORDER BY dow")]
    for r in by_dow:
        r["day"] = dow_names[r["dow"]]
    conn.close()
    payload = {"kpi": kpi, "by_hour": by_hour, "by_weather": by_weather, "routes": route_stats,
            "heatmap": heatmap, "crowd_mix": crowd_mix, "by_dow": by_dow}
    _insights_cache.update(ts=time.time(), data=payload)
    return payload


@router.get("/status", summary="Home-page snapshot: delayed now, crowded now, calmest route")
def status():
    from main import get_predictor
    return status_snapshot(get_predictor())


@router.get("/weather", summary="Current Hyderabad weather")
def weather():
    return weather_now()


@router.get("/events", summary="Today's holidays / festivals / exams")
def events_today():
    from datetime import datetime
    return day_context(datetime.now().strftime("%Y-%m-%d"))


@router.get("/about", summary="Model card: versions, metrics, feedback-loop progress")
def about():
    conn = get_conn()
    models = [dict(r) for r in conn.execute(
        "SELECT model_version, model_type, target, trained_on, mae, rmse, accuracy, f1_macro, "
        "n_training_rows, created_at FROM model_registry ORDER BY created_at DESC, target")]
    reports = conn.execute("SELECT COUNT(*) FROM commuter_reports").fetchone()[0]
    used = conn.execute("SELECT COUNT(*) FROM commuter_reports WHERE used_in_training = 1").fetchone()[0]
    data_range = dict(conn.execute("SELECT MIN(date) a, MAX(date) b FROM trip_logs").fetchone())
    conn.close()

    meta_path = ROOT / "ml" / "artifacts" / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    metrics_path = ROOT / "ml" / "artifacts" / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    # Improvement story for the About page: compare the oldest registered delay
    # version with the currently active one (both scored on the same held-out
    # window). Shown whenever the model has been retrained from reports.
    improvement = None
    delay_versions = [m for m in models if m["target"] == "delay" and m["mae"] is not None]
    if len(delay_versions) >= 2 and used > 0:
        first = delay_versions[-1]
        latest = delay_versions[0]
        improvement = {"from": round(first["mae"], 3), "to": round(latest["mae"], 3),
                       "from_version": first["model_version"], "to_version": latest["model_version"],
                       "reports": used}
    return {
        "active_versions": meta.get("versions", {}),
        "models": models,
        "data": {"from": data_range.get("a"), "to": data_range.get("b"),
                 "provenance": {"routes_stops_timetable": "real (TGSRTC GTFS)",
                                "weather": "real (Open-Meteo ERA5)",
                                "holidays": "real (published calendar)",
                                "delay_and_crowd": "simulated (documented generative model)"}},
        "interval": metrics.get("interval"),
        "reports": {"total": reports, "used_in_training": used},
        "improvement": improvement,
        "retrained_at": meta.get("retrained_at"),
    }


@router.get("/health", summary="Liveness + model presence")
def health():
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM trip_logs").fetchone()[0]
    conn.close()
    art = ROOT / "ml" / "artifacts"
    return {"status": "ok" if (art / "delay_model.joblib").exists() else "model-missing",
            "models": {"delay": (art / "delay_model.joblib").exists(),
                       "crowd": (art / "crowd_model.joblib").exists(),
                       "quantiles": (art / "delay_q10.joblib").exists()},
            "db_rows": n}
