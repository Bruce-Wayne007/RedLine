"""Business logic shared by the routers: weather, calendar context, caches, snapshots."""
from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

from db import get_conn

ROOT = Path(__file__).resolve().parents[1]
LAT, LON = 17.3850, 78.4867
TTL_WEATHER = 15 * 60
TTL_STATUS = 10 * 60

_weather_cache: dict = {"ts": 0, "data": None}
_status_cache: dict = {"ts": 0, "data": None}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------
def _fetch_live() -> dict | None:
    """Current + next 24h precipitation for Hyderabad from Open-Meteo."""
    params = urllib.parse.urlencode({
        "latitude": LAT, "longitude": LON,
        "current": "temperature_2m,precipitation,weather_code",
        "hourly": "precipitation,temperature_2m",
        "forecast_days": 2, "timezone": "Asia/Kolkata",
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "RedLine/1.0",
                                                   "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def weather_now() -> dict:
    """Cached live weather; falls back to the latest stored hour if offline."""
    now = time.time()
    if _weather_cache["data"] and now - _weather_cache["ts"] < TTL_WEATHER:
        return _weather_cache["data"]

    live = _fetch_live()
    if live:
        cur = live.get("current", {})
        h = live.get("hourly", {})
        hourly = [{"time": t, "rain": p, "temp": tc}
                  for t, p, tc in zip(h.get("time", []), h.get("precipitation", []),
                                      h.get("temperature_2m", []))][:36]
        data = {"source": "open-meteo-live", "rainfall_mm": float(cur.get("precipitation") or 0),
                "temperature_c": float(cur.get("temperature_2m") or 28),
                "condition": wmo_label(cur.get("weather_code")), "hourly": hourly,
                "fetched_at": datetime.now().isoformat(timespec="minutes")}
    else:
        conn = get_conn()
        row = conn.execute("SELECT * FROM weather ORDER BY date DESC, hour DESC LIMIT 1").fetchone()
        conn.close()
        data = {"source": "stored-history", "rainfall_mm": row["rainfall_mm"] if row else 0,
                "temperature_c": row["temperature_c"] if row else 28,
                "condition": (row["condition"] if row else "Unknown") + " (cached)",
                "hourly": [], "fetched_at": datetime.now().isoformat(timespec="minutes")}
    _weather_cache.update(ts=now, data=data)
    return data


def weather_for(target: pd.Timestamp) -> tuple[float, float | None]:
    """Rain and temperature for a specific time (live forecast today, stored history before)."""
    today = pd.Timestamp.now().normalize()
    if target >= today - pd.Timedelta(days=1):
        w = weather_now()
        for h in w.get("hourly", []):
            if h["time"][:13] == target.strftime("%Y-%m-%dT%H"):
                return float(h["rain"] or 0), float(h["temp"] or w["temperature_c"])
        return w["rainfall_mm"], w["temperature_c"]
    conn = get_conn()
    row = conn.execute("SELECT rainfall_mm, temperature_c FROM weather WHERE date=? AND hour=?",
                       (target.strftime("%Y-%m-%d"), target.hour)).fetchone()
    conn.close()
    return (row["rainfall_mm"], row["temperature_c"]) if row else (0.0, None)


def wmo_label(code) -> str:
    try:
        code = int(code)
    except (TypeError, ValueError):
        return "Unknown"
    if code == 0:
        return "Clear"
    if code in (1, 2):
        return "Partly Cloudy"
    if code == 3:
        return "Overcast"
    if code in (45, 48):
        return "Fog"
    if 51 <= code <= 57:
        return "Drizzle"
    if 61 <= code <= 67:
        return "Rain"
    if 80 <= code <= 82:
        return "Showers"
    if code >= 95:
        return "Thunderstorm"
    return "Cloudy"


# ---------------------------------------------------------------------------
# calendar context
# ---------------------------------------------------------------------------
def day_context(date: str) -> dict:
    """Holiday flag and event impact for a date, from the events table."""
    conn = get_conn()
    rows = conn.execute("SELECT name, type, impact_level FROM events WHERE date = ?", (date,)).fetchall()
    conn.close()
    impact = max([r["impact_level"] for r in rows], default=0)
    return {
        "is_holiday": int(any(r["type"] == "holiday" for r in rows)),
        "event_impact": impact,
        "festival_impact": max([r["impact_level"] for r in rows if r["type"] in ("festival", "event")], default=0),
        "exam_impact": max([r["impact_level"] for r in rows if r["type"] == "exam"], default=0),
        "events": [{"name": r["name"], "type": r["type"], "impact": r["impact_level"]} for r in rows],
    }


# ---------------------------------------------------------------------------
# static lookups
# ---------------------------------------------------------------------------
_shapes: dict | None = None


def shapes() -> dict:
    global _shapes
    if _shapes is None:
        _shapes = json.loads((ROOT / "data" / "processed" / "route_shapes.json").read_text())
    return _shapes


def validate_route_stop(conn, route_id: str, stop_id: str) -> dict:
    row = conn.execute("""SELECT rs.direction, rs.stop_order, rs.scheduled_offset_min, s.name AS stop_name
                          FROM route_stops rs JOIN stops s USING (stop_id)
                          WHERE rs.route_id = ? AND rs.stop_id = ? LIMIT 1""",
                       (route_id, stop_id)).fetchone()
    if not row:
        raise LookupError(f"Stop {stop_id} is not served by route {route_id}")
    return dict(row)


# ---------------------------------------------------------------------------
# home-page snapshot (cached)
# ---------------------------------------------------------------------------
def _compute_status(predictor) -> dict:
    now = pd.Timestamp.now().floor("5min")
    ctx = day_context(now.strftime("%Y-%m-%d"))
    rain, temp = weather_for(now)
    conn = get_conn()
    routes = conn.execute("""SELECT r.route_id, r.name, r.type,
                                    (SELECT stop_id FROM route_stops WHERE route_id = r.route_id
                                      AND direction = 0 AND stop_order = 8) AS probe_stop
                             FROM routes r ORDER BY r.route_id""").fetchall()
    conn.close()

    results = []
    for r in routes:
        stop = r["probe_stop"]
        if not stop:
            continue
        p = predictor.predict(r["route_id"], stop, now, rainfall_mm=rain,
                              temperature_c=temp, is_holiday=ctx["is_holiday"],
                              event_impact=ctx["event_impact"], festival_impact=ctx["festival_impact"],
                              exam_impact=ctx["exam_impact"], explain=False)
        results.append({"route_id": r["route_id"], "name": r["name"], "type": r["type"],
                        "stop_id": stop, "delay": p["predicted_delay"], "crowd": p["predicted_crowd"],
                        "low": p["predicted_low"], "high": p["predicted_high"]})

    delayed = sorted(results, key=lambda x: -x["delay"])[:3]
    crowded = sorted(results, key=lambda x: ({"Packed": 2, "Moderate": 1, "Empty": 0}[x["crowd"]], -x["delay"]))[:3]
    calm = sorted(results, key=lambda x: x["delay"])[0] if results else None
    return {"generated_at": now.strftime("%Y-%m-%d %H:%M"), "delayed": delayed,
            "crowded": crowded, "calmest": calm, "weather": {"rainfall_mm": rain,
                                                             "temperature_c": temp}, "day": ctx}


def status_snapshot(predictor) -> dict:
    now = time.time()
    if _status_cache["data"] and now - _status_cache["ts"] < TTL_STATUS:
        return _status_cache["data"]
    with _lock:
        if _status_cache["data"] and time.time() - _status_cache["ts"] < TTL_STATUS:
            return _status_cache["data"]
        data = _compute_status(predictor)
        _status_cache.update(ts=time.time(), data=data)
        return data
