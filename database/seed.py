"""
Stage 2.2 - Seed the RedLine SQLite database from the processed CSV files.

Usage:
    python database/seed.py                 # build data/redline.db
    python database/seed.py --db custom.db  # build somewhere else

It is idempotent: the database file is recreated from database/schema.sql every
time, so a fresh clone can reproduce the whole warehouse from the raw GTFS +
weather files in ~2 minutes.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
SCHEMA = ROOT / "database" / "schema.sql"


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.executescript(SCHEMA.read_text())
    return conn


def bulk_insert(conn: sqlite3.Connection, sql: str, df: pd.DataFrame, chunk: int = 50_000) -> None:
    rows = df.itertuples(index=False, name=None)
    batch = []
    for r in rows:
        batch.append(tuple(x.item() if hasattr(x, "item") else x for x in r))
        if len(batch) >= chunk:
            conn.executemany(sql, batch)
            batch.clear()
    if batch:
        conn.executemany(sql, batch)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("REDLINE_DB", str(ROOT / "data" / "redline.db")))
    ap.add_argument("--days", type=int, default=0,
                    help="keep only the last N days of trip_logs (0 = all)")
    args = ap.parse_args()
    db_path = Path(args.db)
    if db_path.exists():
        db_path.unlink()
    for suf in ("-wal", "-shm"):
        Path(str(db_path) + suf).unlink(missing_ok=True)

    t0 = time.time()
    conn = connect(db_path)

    # ---- routes -------------------------------------------------------
    routes = pd.read_csv(P / "routes.csv", dtype={"route_id": str})
    bulk_insert(conn, "INSERT INTO routes VALUES (?,?,?,?,?,?)",
                routes[["route_id", "route_number", "name", "start_stop", "end_stop", "type"]])
    print(f"  routes        {len(routes):>9,}")

    # ---- stops --------------------------------------------------------
    stops = pd.read_csv(P / "stops.csv", dtype={"stop_id": str})
    stops["area"] = stops["area"].fillna("Unknown")
    bulk_insert(conn, "INSERT INTO stops VALUES (?,?,?,?,?,?,?)",
                stops[["stop_id", "name", "latitude", "longitude", "area", "near_colleges", "near_offices"]])
    print(f"  stops         {len(stops):>9,}")

    # ---- route_stops --------------------------------------------------
    rs = pd.read_csv(P / "route_stops.csv", dtype={"route_id": str, "stop_id": str})
    bulk_insert(conn, "INSERT INTO route_stops VALUES (?,?,?,?,?)",
                rs[["route_id", "direction", "stop_id", "stop_order", "scheduled_offset_min"]])
    print(f"  route_stops   {len(rs):>9,}")

    # ---- schedules ----------------------------------------------------
    sc = pd.read_csv(P / "schedules.csv", dtype={"route_id": str})
    bulk_insert(conn, "INSERT INTO schedules VALUES (?,?,?,?,?,?)",
                sc[["schedule_id", "route_id", "direction_id", "departure_time", "depart_min", "day_type"]])
    print(f"  schedules     {len(sc):>9,}")

    # ---- weather (real, hourly) ---------------------------------------
    w = pd.read_csv(ROOT / "data" / "raw" / "weather_hourly.csv", dtype={"date": str})
    bulk_insert(conn, "INSERT OR REPLACE INTO weather VALUES (?,?,?,?,?)",
                w[["date", "hour", "rainfall_mm", "temperature_c", "condition"]])
    print(f"  weather       {len(w):>9,}")

    # ---- events -------------------------------------------------------
    ev = pd.read_csv(P / "events.csv", dtype={"date": str})
    bulk_insert(conn, "INSERT OR IGNORE INTO events (date,name,type,impact_level) VALUES (?,?,?,?)",
                ev[["date", "name", "type", "impact_level"]])
    print(f"  events        {len(ev):>9,}")

    # ---- trip_logs (the big one) --------------------------------------
    # the observation log ships xz-compressed (~22 MB, under GitHub's 25 MB web
    # upload limit); gzip is also accepted for freshly generated data
    log_path = P / "trip_logs.csv.xz"
    if not log_path.exists():
        log_path = P / "trip_logs.csv.gz"
    DTL = {"route_id": str, "stop_id": str, "date": str}
    TL_COLS = ["trip_id", "route_id", "direction", "stop_id", "stop_order", "date",
               "scheduled_time", "actual_time", "delay_min", "crowd_level", "crowd_score",
               "hour", "dow", "rainfall_mm", "temperature_c", "is_holiday", "source"]
    TL_SQL = """INSERT INTO trip_logs
        (trip_id, route_id, direction, stop_id, stop_order, date, scheduled_time, actual_time,
         delay_min, crowd_level, crowd_score, hour, dow, rainfall_mm, temperature_c, is_holiday, source)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""

    cutoff = None
    if args.days:
        # serverless hosts (Vercel) run in a ~1 GB function with a small /tmp, so
        # they keep only the most recent N days and read the log in chunks: the
        # full file is 1.98M rows, which would otherwise peak near the memory cap.
        last_day = pd.to_datetime(pd.read_csv(log_path, usecols=["date"])["date"]).max()
        cutoff = (last_day - pd.Timedelta(days=args.days - 1)).strftime("%Y-%m-%d")
        print(f"  (slim warehouse: last {args.days} days, from {cutoff})")

    n_tl = 0
    for chunk in pd.read_csv(log_path, dtype=DTL, chunksize=250_000):
        if cutoff:
            chunk = chunk[chunk["date"] >= cutoff]
        if chunk.empty:
            continue
        bulk_insert(conn, TL_SQL, chunk[TL_COLS])
        conn.commit()                    # keeps the WAL from doubling on disk
        n_tl += len(chunk)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    print(f"  trip_logs     {n_tl:>9,}")

    # ---- model_registry (mirror of ml/artifacts/metrics.json) ---------
    # A fresh warehouse starts with an empty registry; re-register every
    # model that was actually evaluated so the About page is populated.
    metrics_path = ROOT / "ml" / "artifacts" / "metrics.json"
    meta_path = ROOT / "ml" / "artifacts" / "meta.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        trained_on = meta.get("trained_on", "2026-05-01..2026-10-15")
        n_train = int(meta.get("n_train") or 0)
        created = metrics.get("trained_at") or datetime.now().isoformat(timespec="seconds")
        rows = []
        for name, r in metrics.get("delay", {}).items():
            rows.append((f"delay-{name.lower()}-v1", name, "delay", trained_on,
                         r.get("mae"), r.get("rmse"), None, None, n_train,
                         json.dumps({k: r.get(k) for k in ("mae", "rmse", "r2")}), created))
        for name, r in metrics.get("crowd", {}).items():
            rows.append((f"crowd-{name.lower()}-v1", name, "crowd", trained_on,
                         None, None, r.get("accuracy"), r.get("f1_macro"), n_train,
                         json.dumps({k: r.get(k) for k in ("accuracy", "f1_macro")}), created))
        # the versions currently active (possibly retrained from reports) must
        # exist too, otherwise the model card cannot find them
        versions = meta.get("versions", {})
        known = {r[0] for r in rows}
        dm, cm = meta.get("delay_metrics", {}), meta.get("crowd_metrics", {})
        retrained = meta.get("retrained_at") or created
        if versions.get("delay") and versions["delay"] not in known:
            rows.append((versions["delay"], "LightGBM", "delay", trained_on,
                         dm.get("mae"), dm.get("rmse"), None, None, n_train,
                         json.dumps(dm), retrained))
        if versions.get("crowd") and versions["crowd"] not in known:
            rows.append((versions["crowd"], "LightGBM", "crowd", trained_on,
                         None, None, cm.get("accuracy"), cm.get("f1_macro"), n_train,
                         json.dumps(cm), retrained))
        conn.executemany("""INSERT OR REPLACE INTO model_registry
            (model_version, model_type, target, trained_on, mae, rmse, accuracy, f1_macro,
             n_training_rows, metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows)
        print(f"  model_registry{len(rows):>9,}")

    conn.commit()
    conn.execute("ANALYZE")
    conn.commit()

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("routes", "stops", "route_stops", "schedules", "weather", "events",
                        "trip_logs", "commuter_reports", "predictions", "model_registry")}
    conn.close()
    print(f"\nDatabase built at {db_path} in {time.time() - t0:.1f}s "
          f"({db_path.stat().st_size / 1e6:.0f} MB)")
    print("  " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
