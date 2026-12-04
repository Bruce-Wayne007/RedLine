"""Tests for the data pipeline: schema, integrity rules and leak-free features."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mem_db():
    """Schema loaded into an in-memory database (fast, isolated)."""
    conn = sqlite3.connect(":memory:")
    conn.executescript((ROOT / "database" / "schema.sql").read_text())
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def warehouse():
    conn = sqlite3.connect(ROOT / "data" / "redline.db")
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
def test_all_tables_exist(mem_db):
    tables = {r[0] for r in mem_db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {"routes", "stops", "route_stops", "schedules", "trip_logs", "weather",
                "events", "commuter_reports", "predictions", "model_registry"}
    assert expected <= tables


def test_indexes_exist(mem_db):
    idx = {r[0] for r in mem_db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_trip_logs_route_stop_time" in idx
    assert "idx_trip_logs_date" in idx
    assert "idx_reports_route_time" in idx


def test_foreign_keys_enforced(mem_db):
    mem_db.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        mem_db.execute("""INSERT INTO route_stops (route_id, direction, stop_id, stop_order,
                           scheduled_offset_min) VALUES ('nope', 0, 'nope', 1, 0)""")


def test_crowd_level_constraint(mem_db):
    mem_db.execute("INSERT INTO routes VALUES ('X','X','t','a','b','City Ordinary')")
    mem_db.execute("INSERT INTO stops VALUES ('S','s',17.4,78.4,'a',0,0)")
    with pytest.raises(sqlite3.IntegrityError):
        mem_db.execute("""INSERT INTO trip_logs (trip_id, route_id, direction, stop_id, stop_order,
            date, scheduled_time, actual_time, delay_min, crowd_level, crowd_score, hour, dow,
            rainfall_mm, temperature_c, is_holiday, source)
            VALUES ('t','X',0,'S',1,'2026-01-01','2026-01-01 08:00','2026-01-01 08:05',5,'Full',50,8,3,0,28,0,'simulated')""")


# ---------------------------------------------------------------------------
# real data integrity
# ---------------------------------------------------------------------------
def test_routes_and_stops_loaded(warehouse):
    assert warehouse.execute("SELECT COUNT(*) FROM routes").fetchone()[0] == 14
    assert warehouse.execute("SELECT COUNT(*) FROM stops").fetchone()[0] > 400


def test_stops_are_in_hyderabad(warehouse):
    # Greater Hyderabad bbox, widened west to include Patancheru/Rudraram stops
    rows = warehouse.execute("SELECT latitude, longitude FROM stops").fetchall()
    assert all(17.0 <= lat <= 17.7 and 78.1 <= lon <= 78.8 for lat, lon in rows)


def test_route_stop_offsets_are_monotonic(warehouse):
    df = pd.read_sql_query(
        "SELECT route_id, direction, stop_order, scheduled_offset_min FROM route_stops "
        "ORDER BY route_id, direction, stop_order", warehouse)
    for _, g in df.groupby(["route_id", "direction"]):
        assert g.stop_order.is_monotonic_increasing
        assert g.scheduled_offset_min.is_monotonic_increasing
        assert g.scheduled_offset_min.iloc[0] == 0


def test_trip_logs_within_route(warehouse):
    bad = warehouse.execute("""
        SELECT COUNT(*) FROM trip_logs t
        LEFT JOIN route_stops rs ON rs.route_id = t.route_id AND rs.direction = t.direction
                                AND rs.stop_order = t.stop_order
        WHERE rs.stop_id IS NULL OR rs.stop_id != t.stop_id
    """).fetchone()[0]
    assert bad == 0


def test_delay_distribution_is_plausible(warehouse):
    stats = warehouse.execute(
        "SELECT AVG(delay_min), MAX(delay_min), MIN(delay_min) FROM trip_logs").fetchone()
    assert 2 < stats[0] < 12, "mean delay should be a few minutes"
    assert stats[1] <= 95 and stats[2] >= -3


def test_weather_has_no_negative_rain(warehouse):
    assert warehouse.execute("SELECT COUNT(*) FROM weather WHERE rainfall_mm < 0").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def test_lag_features_are_causal():
    """A lag must come from a strictly earlier observation, never the same row."""
    from features import add_lag_features
    df = pd.DataFrame({
        "route_id": ["1"] * 6, "stop_id": ["a"] * 6, "direction": [0] * 6, "stop_order": [1] * 6,
        "hour": [8] * 6, "date": ["2026-05-01"] * 6,
        "scheduled_time": [f"2026-05-01 08:0{i}" for i in range(6)],
        "delay_min": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    out = add_lag_features(df)
    assert out.iloc[1]["lag_prev_delay"] == 1.0
    assert out.iloc[2]["lag_prev_delay"] == 2.0
    # last-3 mean at row 3 = mean(1,2,3)
    assert out.iloc[3]["lag_roll3_mean"] == pytest.approx(2.0)
    assert out["lag_prev_delay"].iloc[0] == pytest.approx(out["delay_min"].mean())


def test_feature_frame_has_no_nulls():
    from features import build_training_frame, connect, features_for, route_code_map
    conn = connect(ROOT / "data" / "redline.db")
    df, _ = build_training_frame(conn, "2026-10-01", "2026-10-05")
    feats = features_for(route_code_map(conn))
    X = df[feats]
    assert len(X) > 1000
    assert not X.isna().any().any()
    conn.close()
