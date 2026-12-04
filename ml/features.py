"""
Stage 3.1 - Feature engineering for RedLine.

Two rules drive everything here:

1. NO LEAKAGE. Every feature must be knowable *before* the bus reaches the stop.
   Lag features use `shift(1)` (strictly past observations) and the train/test
   split is chronological, never shuffled.

2. TRAIN = SERVE. The same features are built two ways:
      * `build_training_frame()`  -> vectorised pandas over the whole warehouse
      * `live_features()`         -> SQL lookups for one (route, stop, time)
   Both use the definitions in LAG_QUERIES so the model sees the same thing
   in training and in production.

Features
--------
calendar   : hour, minute_of_day, dow, is_weekend, is_holiday, month, day_of_month
weather    : rainfall_mm, is_rain, temperature_c
transit    : route_code, direction, stop_order, stop_order_ratio, route_n_stops,
             scheduled_offset_min
demand     : near_colleges, near_offices, event_impact, festival_impact, exam_impact
lags       : lag_prev_delay, lag_roll3_mean, lag_route_hour_7d, lag_route_day_7d
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# REDLINE_DB lets a host (e.g. Render with a persistent disk) point at a
# writable copy of the warehouse; defaults to the in-repo location.
DB = Path(os.environ.get("REDLINE_DB", ROOT / "data" / "redline.db"))

# Route identity is one-hot encoded (14 flags). This keeps every model family -
# linear, forest, boosting - on the same footing and sidesteps LightGBM's
# pandas-categorical quirks when the sklearn wrapper converts to numpy.
BASE_FEATURES = [
    # calendar
    "hour", "minute_of_day", "dow", "is_weekend", "is_holiday", "month", "day_of_month",
    # weather
    "rainfall_mm", "is_rain", "temperature_c",
    # transit
    "direction", "stop_order", "stop_order_ratio", "route_n_stops",
    "scheduled_offset_min",
    # demand context
    "near_colleges", "near_offices", "event_impact", "festival_impact", "exam_impact",
    # causal lags
    "lag_prev_delay", "lag_roll3_mean", "lag_route_hour_7d", "lag_route_day_7d",
]
FEATURES = BASE_FEATURES  # extended with route flags by features_for()
TARGET_DELAY = "delay_min"
TARGET_CROWD = "crowd_level"
CROWD_CLASSES = ["Empty", "Moderate", "Packed"]

# Plain-English explanations used by the "Why?" panel (SHAP feature -> reason)
REASON_TEXT = {
    "hour": "Peak-hour congestion",
    "minute_of_day": "Time-of-day traffic pattern",
    "dow": "Weekday traffic pattern",
    "is_weekend": "Weekend timetable is lighter",
    "is_holiday": "Public holiday - offices and colleges closed",
    "rainfall_mm": "Rain is slowing traffic",
    "is_rain": "Wet roads are slowing traffic",
    "temperature_c": "Hot weather",
    "direction": "Direction of travel against the flow",
    "stop_order": "Position along the route",
    "stop_order_ratio": "Delays accumulate further along the route",
    "route_n_stops": "Long route with many stops",
    "scheduled_offset_min": "Time already spent on the route",
    "near_colleges": "College zone - heavy student boarding",
    "near_offices": "Office hub - heavy commuter boarding",
    "event_impact": "Festival or city event increasing demand",
    "festival_impact": "Festival crowds",
    "exam_impact": "Exam season travel",
    "lag_prev_delay": "The previous bus on this route was already late",
    "lag_roll3_mean": "Buses on this route have been running late today",
    "lag_route_hour_7d": "This route is usually slow at this hour",
    "lag_route_day_7d": "This route has had a rough week",
}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def connect(db_path: Path | str = DB) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def load_warehouse(conn: sqlite3.Connection, start: str, end: str) -> pd.DataFrame:
    """Pull trip observations plus their static/context features in one query."""
    q = """
    SELECT t.route_id, t.direction, t.stop_id, t.stop_order, t.date,
           t.scheduled_time, t.hour, t.dow, t.rainfall_mm, t.temperature_c,
           t.delay_min, t.crowd_level, t.crowd_score, t.is_holiday,
           s.near_colleges, s.near_offices,
           rs.scheduled_offset_min,
           COALESCE(e.impact, 0)          AS event_impact,
           COALESCE(e.festival, 0)        AS festival_impact,
           COALESCE(e.exam, 0)            AS exam_impact
    FROM trip_logs t
    JOIN stops s        ON s.stop_id = t.stop_id
    JOIN route_stops rs ON rs.route_id = t.route_id
                       AND rs.direction = t.direction
                       AND rs.stop_order = t.stop_order
    LEFT JOIN (
        SELECT date,
               MAX(impact_level)                                        AS impact,
               MAX(CASE WHEN type IN ('festival','event') THEN impact_level END) AS festival,
               MAX(CASE WHEN type = 'exam' THEN impact_level END)       AS exam
        FROM events GROUP BY date
    ) e ON e.date = t.date
    WHERE t.date BETWEEN ? AND ?
    ORDER BY t.scheduled_time
    """
    df = pd.read_sql_query(q, conn, params=(start, end))
    return df


# ---------------------------------------------------------------------------
# static attributes
# ---------------------------------------------------------------------------
def route_attributes(conn: sqlite3.Connection) -> pd.DataFrame:
    q = """
    SELECT r.route_id, r.name, r.type, COUNT(rs.stop_id) AS route_n_stops
    FROM routes r
    JOIN route_stops rs ON rs.route_id = r.route_id AND rs.direction = 0
    GROUP BY r.route_id
    """
    return pd.read_sql_query(q, conn)


def route_code_map(conn: sqlite3.Connection) -> dict[str, int]:
    routes = pd.read_sql_query("SELECT route_id FROM routes ORDER BY route_id", conn)
    return {rid: i for i, rid in enumerate(routes.route_id)}


# ---------------------------------------------------------------------------
# lag features (training, vectorised)
# ---------------------------------------------------------------------------
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly-past aggregates: previous trip, last 3 trips, 7-day route baselines."""
    df = df.sort_values(["route_id", "stop_id", "scheduled_time"]).copy()
    key = ["route_id", "stop_id"]
    g = df.groupby(key, sort=False)["delay_min"]
    df["lag_prev_delay"] = g.shift(1)
    df["lag_roll3_mean"] = df.groupby(key, sort=False)["delay_min"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )

    # route-hour baseline over the previous 7 days (daily means, then averaged)
    daily = (df.groupby(["route_id", "hour", "date"])["delay_min"].mean()
             .reset_index().sort_values(["route_id", "hour", "date"]))
    daily["lag_route_hour_7d"] = (daily.groupby(["route_id", "hour"])["delay_min"]
                                  .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean()))
    df = df.merge(daily[["route_id", "hour", "date", "lag_route_hour_7d"]],
                  on=["route_id", "hour", "date"], how="left")

    # route-level baseline over the previous 7 days
    rd = (df.groupby(["route_id", "date"])["delay_min"].mean()
          .reset_index().sort_values(["route_id", "date"]))
    rd["lag_route_day_7d"] = (rd.groupby("route_id")["delay_min"]
                              .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean()))
    df = df.merge(rd[["route_id", "date", "lag_route_day_7d"]], on=["route_id", "date"], how="left")

    # cold-start fallbacks: route average, then global average
    route_mean = df.groupby("route_id")["delay_min"].transform("mean")
    for col in ["lag_prev_delay", "lag_roll3_mean", "lag_route_hour_7d", "lag_route_day_7d"]:
        df[col] = df[col].fillna(route_mean).fillna(df["delay_min"].mean())
    return df


def features_for(code_map: dict[str, int]) -> list[str]:
    """The exact column order every model is trained and served with."""
    return BASE_FEATURES + [f"route_{rid}" for rid in code_map]


def add_base_features(df: pd.DataFrame, code_map: dict[str, int], route_attrs: pd.DataFrame) -> pd.DataFrame:
    df["minute_of_day"] = df["hour"] * 60 + df["scheduled_time"].str[14:16].astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = df["scheduled_time"].str[5:7].astype(int)
    df["day_of_month"] = df["scheduled_time"].str[8:10].astype(int)
    df["is_rain"] = (df["rainfall_mm"] > 0.2).astype(int)
    for rid in code_map:
        df[f"route_{rid}"] = (df["route_id"] == rid).astype("int8")
    df = df.merge(route_attrs[["route_id", "route_n_stops"]], on="route_id", how="left")
    max_order = df.groupby(["route_id", "direction"])["stop_order"].transform("max")
    df["stop_order_ratio"] = df["stop_order"] / max_order
    return df


def build_training_frame(conn: sqlite3.Connection, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Loading warehouse rows {start} .. {end} ...")
    df = load_warehouse(conn, start, end)
    print(f"  {len(df):,} observations")
    code_map = route_code_map(conn)
    attrs = route_attributes(conn)
    df = add_base_features(df, code_map, attrs)
    print("  computing causal lag features ...")
    df = add_lag_features(df)
    return df, attrs


# ---------------------------------------------------------------------------
# live features (inference)
# ---------------------------------------------------------------------------
def live_lag_features(conn: sqlite3.Connection, route_id: str, stop_id: str,
                      target_ts: str, hour: int, route_mean: float | None = None) -> dict:
    """Exactly the same four lag features, read from the database as of `target_ts`."""
    cur = conn.cursor()
    cur.execute("""
        SELECT delay_min FROM trip_logs
        WHERE route_id = ? AND stop_id = ? AND scheduled_time < ?
        ORDER BY scheduled_time DESC LIMIT 3
    """, (route_id, stop_id, target_ts))
    last3 = [r[0] for r in cur.fetchall()]
    prev = last3[0] if last3 else None
    roll3 = float(np.mean(last3)) if last3 else None

    win_start = (pd.Timestamp(target_ts) - pd.Timedelta(days=7)).strftime("%Y-%m-%d %H:%M")
    cur.execute("""
        SELECT AVG(d) FROM (
            SELECT date, AVG(delay_min) AS d FROM trip_logs
            WHERE route_id = ? AND hour = ? AND scheduled_time >= ? AND scheduled_time < ?
            GROUP BY date)
    """, (route_id, hour, win_start, target_ts))
    route_hour = cur.fetchone()[0]

    cur.execute("""
        SELECT AVG(d) FROM (
            SELECT date, AVG(delay_min) AS d FROM trip_logs
            WHERE route_id = ? AND scheduled_time >= ? AND scheduled_time < ?
            GROUP BY date)
    """, (route_id, win_start, target_ts))
    route_day = cur.fetchone()[0]

    if route_mean is None:
        cur.execute("SELECT AVG(delay_min) FROM trip_logs WHERE route_id = ?", (route_id,))
        route_mean = cur.fetchone()[0] or 5.0

    return {
        "lag_prev_delay": prev if prev is not None else route_mean,
        "lag_roll3_mean": roll3 if roll3 is not None else route_mean,
        "lag_route_hour_7d": route_hour if route_hour is not None else route_mean,
        "lag_route_day_7d": route_day if route_day is not None else route_mean,
    }


def live_features(conn: sqlite3.Connection, route_id: str, stop_id: str, target: pd.Timestamp,
                  rainfall_mm: float = 0.0, temperature_c: float | None = None,
                  is_holiday: int = 0, event_impact: int = 0, festival_impact: int = 0,
                  exam_impact: int = 0, code_map: dict | None = None,
                  attrs: pd.DataFrame | None = None,
                  features: list[str] | None = None,
                  rs_meta: dict | None = None, stop_meta: dict | None = None,
                  route_mean: float | None = None) -> pd.DataFrame:
    """Build a single-row feature frame for /predict and /best-time."""
    code_map = code_map or route_code_map(conn)
    attrs = route_attributes(conn) if attrs is None else attrs

    if rs_meta is not None:
        meta = rs_meta.get((route_id, stop_id))
        if meta is None:
            raise ValueError(f"stop {stop_id} is not on route {route_id}")
        direction, stop_order, offset = meta
    else:
        rs = pd.read_sql_query(
            "SELECT direction, stop_order, scheduled_offset_min FROM route_stops "
            "WHERE route_id = ? AND stop_id = ? ORDER BY direction LIMIT 1",
            conn, params=(route_id, stop_id))
        if rs.empty:
            raise ValueError(f"stop {stop_id} is not on route {route_id}")
        direction = int(rs.direction.iloc[0])
        stop_order = int(rs.stop_order.iloc[0])
        offset = int(rs.scheduled_offset_min.iloc[0])
    n_stops = int(attrs.loc[attrs.route_id == route_id, "route_n_stops"].iloc[0])
    if stop_meta is not None:
        near_col, near_off = stop_meta[stop_id]
    else:
        stop = pd.read_sql_query("SELECT near_colleges, near_offices FROM stops WHERE stop_id = ?",
                                 conn, params=(stop_id,)).iloc[0]
        near_col, near_off = int(stop.near_colleges), int(stop.near_offices)

    ts = target.strftime("%Y-%m-%d %H:%M")
    lags = live_lag_features(conn, route_id, stop_id, ts, target.hour, route_mean=route_mean)
    if temperature_c is None:
        w = pd.read_sql_query(
            "SELECT temperature_c FROM weather WHERE date = ? AND hour = ?",
            conn, params=(target.strftime("%Y-%m-%d"), target.hour))
        temperature_c = float(w.temperature_c.iloc[0]) if not w.empty else 28.0

    row = {
        "hour": target.hour, "minute_of_day": target.hour * 60 + target.minute,
        "dow": target.dayofweek, "is_weekend": int(target.dayofweek >= 5),
        "is_holiday": is_holiday, "month": target.month, "day_of_month": target.day,
        "rainfall_mm": float(rainfall_mm), "is_rain": int(rainfall_mm > 0.2),
        "temperature_c": float(temperature_c),
        "direction": direction, "stop_order": stop_order,
        "stop_order_ratio": stop_order / max(n_stops, 1), "route_n_stops": n_stops,
        "scheduled_offset_min": offset,
        "near_colleges": near_col, "near_offices": near_off,
        "event_impact": event_impact, "festival_impact": festival_impact, "exam_impact": exam_impact,
        **lags,
        **{f"route_{rid}": int(rid == route_id) for rid in code_map},
    }
    cols = features or features_for(code_map)
    return pd.DataFrame([row])[cols]
