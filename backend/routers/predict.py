"""/predict and /best-time - the core of the product."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from db import get_conn
from schemas import BestTimeOut, PredictionOut
from services import day_context, validate_route_stop, weather_for

router = APIRouter(tags=["prediction"])

CROWD_SCORE = {"Empty": 0, "Moderate": 1, "Packed": 2}
SCORE_PENALTY = {"Empty": 0.0, "Moderate": 5.0, "Packed": 15.0}


def parse_time(time_str: str | None) -> pd.Timestamp:
    """Accept 'HH:MM' (today, or tomorrow if already passed) or full ISO datetime."""
    now = pd.Timestamp.now()
    if not time_str:
        return now.floor("5min")
    try:
        if len(time_str) <= 5:
            t = pd.Timestamp(f"{now.date()} {time_str}")
            if t < now - pd.Timedelta(minutes=10):
                t += pd.Timedelta(days=1)  # planning for tomorrow morning
            return t
        return pd.Timestamp(time_str)
    except Exception:
        raise HTTPException(422, "Time must look like '18:30' or '2026-12-04 18:30'")


@router.get("/predict", response_model=PredictionOut, summary="Predict delay and crowd for a route + stop")
def predict(route_id: str = Query(..., description="e.g. 219"),
            stop_id: str = Query(..., description="GTFS stop id"),
            time: str | None = Query(None, description="'18:30' or 'YYYY-MM-DD HH:MM'"),
            explain: bool = Query(True, description="include SHAP 'Why?' reasons")):
    from main import get_predictor  # late import: keeps the model out of the import graph
    predictor = get_predictor()
    conn = get_conn()
    try:
        validate_route_stop(conn, route_id, stop_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc))

    target = parse_time(time)
    if target > pd.Timestamp.now() + pd.Timedelta(days=7):
        raise HTTPException(422, "Predictions are available up to 7 days ahead")

    ctx = day_context(target.strftime("%Y-%m-%d"))
    rain, temp = weather_for(target)
    out = predictor.predict(route_id, stop_id, target, rainfall_mm=rain or 0, temperature_c=temp,
                            is_holiday=ctx["is_holiday"], event_impact=ctx["event_impact"],
                            festival_impact=ctx["festival_impact"], exam_impact=ctx["exam_impact"],
                            explain=explain)

    # ---- alternatives: what if you leave 10/20 min earlier or later? ----
    alternatives = []
    for delta in (-20, -10, 10, 20):
        t = target + pd.Timedelta(minutes=delta)
        p = predictor.predict(route_id, stop_id, t, rainfall_mm=rain or 0, temperature_c=temp,
                              is_holiday=ctx["is_holiday"], event_impact=ctx["event_impact"],
                              festival_impact=ctx["festival_impact"], exam_impact=ctx["exam_impact"],
                              explain=False)
        alternatives.append({
            "delta_min": delta, "time": t.strftime("%H:%M"),
            "delay": p["predicted_delay"], "crowd": p["predicted_crowd"],
            "crowd_confidence": p["crowd_confidence"],
            "score": round(p["predicted_delay"] + SCORE_PENALTY[p["predicted_crowd"]], 1),
        })
    here = out["predicted_delay"] + SCORE_PENALTY[out["predicted_crowd"]]
    best = min(alternatives, key=lambda a: a["score"]) if alternatives else None
    if best and best["score"] < here - 1:
        diff = CROWD_SCORE[out["predicted_crowd"]] - CROWD_SCORE[best["crowd"]]
        if diff > 0:
            msg = f"Leave {abs(best['delta_min'])} min {'earlier' if best['delta_min'] < 0 else 'later'} — " \
                  f"{int(diff * 40)}% less crowded"
        else:
            msg = f"Leave {abs(best['delta_min'])} min {'earlier' if best['delta_min'] < 0 else 'later'} — " \
                  f"about {round(here - best['score'])} min less waiting"
    else:
        msg = "This is already the best slot in the next 40 minutes"
    out["alternatives"] = alternatives
    out["suggestion"] = msg

    # ---- enrich + audit ----
    route = conn.execute("SELECT name FROM routes WHERE route_id = ?", (route_id,)).fetchone()
    stop = conn.execute("SELECT name FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
    out["route_name"] = route["name"] if route else route_id
    out["stop_name"] = stop["name"] if stop else stop_id
    out["weather"] = {"rainfall_mm": rain, "temperature_c": temp,
                      "condition": "Rain" if (rain or 0) > 0.2 else "Dry"}
    out["day_events"] = ctx["events"]
    conn.execute("""INSERT INTO predictions (route_id, stop_id, target_time, predicted_delay,
                    predicted_low, predicted_high, predicted_crowd, confidence, model_version)
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                 (route_id, stop_id, out["target_time"], out["predicted_delay"], out["predicted_low"],
                  out["predicted_high"], out["predicted_crowd"], out["confidence"],
                  out["model_version"]))
    conn.commit()
    conn.close()
    return out


@router.get("/best-time", response_model=BestTimeOut, summary="Best departure time inside a window")
def best_time(route_id: str = Query(...), stop_id: str = Query(...),
              start: str | None = Query(None, description="HH:MM, defaults to now"),
              end: str | None = Query(None, description="HH:MM, defaults to +3h"),
              step_min: int = Query(10, ge=5, le=30)):
    from main import get_predictor
    predictor = get_predictor()
    conn = get_conn()
    try:
        validate_route_stop(conn, route_id, stop_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    conn.close()

    now = pd.Timestamp.now()
    t_start = parse_time(start) if start else now.floor("5min")
    t_end = parse_time(end) if end else t_start + pd.Timedelta(hours=3)
    if t_end <= t_start:
        raise HTTPException(422, "The end of the window must be after the start")
    if t_end - t_start > pd.Timedelta(hours=12):
        raise HTTPException(422, "Window too large - please pick a window of 12 hours or less")

    ctx = day_context(t_start.strftime("%Y-%m-%d"))
    rain, _ = weather_for(t_start)
    try:
        return predictor.best_time(route_id, stop_id, t_start, t_end, step_min=step_min,
                                   rainfall_mm=rain or 0, is_holiday=ctx["is_holiday"])
    except ValueError as exc:
        raise HTTPException(422, str(exc))
