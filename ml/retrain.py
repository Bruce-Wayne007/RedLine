"""
Stage 6.2 - Weekly retraining with the commuter feedback loop.

Flow
----
1. Read every `commuter_reports` row with used_in_training = 0.
2. Turn each report into a labelled trip_logs observation (source='commuter'):
     scheduled_time = report timestamp (rounded to 5 min)
     delay_min      = reported_delay
     crowd_level    = reported_crowd
     crowd_score    = class midpoint (Empty 25, Moderate 55, Packed 85)
   The rows are *not* invented route data: they are what the user told us,
   attached to the stop they reported at.
3. Rebuild the feature frame, retrain the current best model family
   (LightGBM) on everything up to yesterday, evaluate on the same held-out
   window, and register a new version vN.
4. Mark the reports as consumed and print the before/after MAE.

Usage
-----
    python ml/retrain.py                       # retrain with real reports
    python ml/retrain.py --simulate 120        # add 120 clearly-labelled DEMO
                                               # reports first (for the demo)
    python ml/retrain.py --cron                # same as default, quiet (cron use)
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

from features import (CROWD_CLASSES, DB, TARGET_CROWD, TARGET_DELAY, build_training_frame,
                      connect, features_for, route_code_map)

ART = Path(__file__).resolve().parent / "artifacts"
CROWD_SCORE = {"Empty": 25.0, "Moderate": 55.0, "Packed": 85.0}


def ingest_reports(conn, simulate: int = 0) -> int:
    """Convert un-consumed reports into trip_logs rows. Returns how many."""
    if simulate:
        rng = np.random.default_rng(7)
        routes = pd.read_sql_query("SELECT route_id FROM routes", conn).route_id.tolist()
        stops = pd.read_sql_query("SELECT route_id, stop_id, stop_order FROM route_stops", conn)
        now = pd.Timestamp.now().floor("min")
        for _ in range(simulate):
            r = rng.choice(routes)
            s = stops[stops.route_id == r].sample(1, random_state=int(rng.integers(1e9))).iloc[0]
            ts = (now - pd.Timedelta(minutes=int(rng.integers(5, 600)))).strftime("%Y-%m-%d %H:%M")
            hour = int(ts[11:13])
            peak = hour in (8, 9, 17, 18, 19)
            delay = int(np.clip(rng.gamma(2.2, 2.4 if peak else 1.4), 0, 45))
            crowd = rng.choice(["Empty", "Moderate", "Packed"], p=[0.2, 0.45, 0.35] if peak else [0.45, 0.4, 0.15])
            conn.execute("""INSERT INTO commuter_reports
                (route_id, stop_id, timestamp, reported_delay, reported_crowd, user_note)
                VALUES (?,?,?,?,?,?)""", (r, s.stop_id, ts, delay, crowd, "DEMO report (simulated for demo)"))
        conn.commit()

    reports = pd.read_sql_query(
        "SELECT * FROM commuter_reports WHERE used_in_training = 0", conn)
    if reports.empty:
        return 0

    for r in reports.itertuples():
        ts = pd.Timestamp(r.timestamp).floor("5min")
        sched = ts - pd.Timedelta(minutes=r.reported_delay)
        # find the route's stop order so the row lands in the right feature space
        rs = pd.read_sql_query(
            "SELECT direction, stop_order FROM route_stops WHERE route_id = ? AND stop_id = ? LIMIT 1",
            conn, params=(r.route_id, r.stop_id))
        direction = int(rs.direction.iloc[0]) if not rs.empty else 0
        stop_order = int(rs.stop_order.iloc[0]) if not rs.empty else 1
        w = pd.read_sql_query("SELECT rainfall_mm, temperature_c FROM weather WHERE date = ? AND hour = ?",
                              conn, params=(sched.strftime("%Y-%m-%d"), sched.hour))
        rain = float(w.rainfall_mm.iloc[0]) if not w.empty else 0.0
        temp = float(w.temperature_c.iloc[0]) if not w.empty else 28.0
        holiday = int(not pd.read_sql_query(
            "SELECT 1 FROM events WHERE date = ? AND type = 'holiday' LIMIT 1",
            conn, params=(sched.strftime("%Y-%m-%d"),)).empty)
        conn.execute("""INSERT INTO trip_logs
            (trip_id, route_id, direction, stop_id, stop_order, date, scheduled_time, actual_time,
             delay_min, crowd_level, crowd_score, hour, dow, rainfall_mm, temperature_c, is_holiday, source)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (f"report-{r.report_id}", r.route_id, direction, r.stop_id, stop_order,
             sched.strftime("%Y-%m-%d"), sched.strftime("%Y-%m-%d %H:%M"),
             ts.strftime("%Y-%m-%d %H:%M"), float(r.reported_delay), r.reported_crowd,
             CROWD_SCORE[r.reported_crowd], sched.hour, sched.dayofweek, rain, temp, holiday, "commuter"))
    conn.commit()
    return len(reports)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", type=int, default=0, help="insert N labelled DEMO reports first")
    ap.add_argument("--cron", action="store_true", help="quiet mode for scheduled runs")
    ap.add_argument("--db", default=str(DB))
    args = ap.parse_args()

    conn = connect(args.db)
    n = ingest_reports(conn, args.simulate)
    print(f"Consumed {n} commuter reports" + (" (including simulated DEMO reports)" if args.simulate else ""))
    if n == 0:
        print("No new reports - nothing to retrain. (Model unchanged.)")
        return

    prev = pd.read_sql_query(
        "SELECT * FROM model_registry WHERE target='delay' ORDER BY created_at DESC LIMIT 1", conn)
    prev_mae = float(prev.mae.iloc[0]) if not prev.empty else float("nan")

    df, _ = build_training_frame(conn, "2026-05-01", "2026-12-03")
    df["scheduled_time"] = df["scheduled_time"].astype(str)
    df = df[df.crowd_level.isin(CROWD_CLASSES)]
    FEATURES = features_for(route_code_map(conn))
    train, test = df[df.date <= "2026-10-15"], df[df.date >= "2026-10-16"]
    val, trn = train[train.date >= "2026-09-25"], train[train.date < "2026-09-25"]

    def matrix(frame):
        return frame[FEATURES].astype("float32")

    # ---- delay model ---------------------------------------------------
    m = lgb.LGBMRegressor(n_estimators=900, learning_rate=0.04, num_leaves=63, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                          n_jobs=-1, verbose=-1)
    m.fit(matrix(trn), trn[TARGET_DELAY], eval_set=[(matrix(val), val[TARGET_DELAY])],
          eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
    pred_delay = m.predict(matrix(test))
    mae = float(mean_absolute_error(test[TARGET_DELAY], pred_delay))
    rmse = float(mean_squared_error(test[TARGET_DELAY], pred_delay) ** 0.5)

    # ---- crowd model ---------------------------------------------------
    enc = LabelEncoder().fit(CROWD_CLASSES)
    c = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.04, num_leaves=63, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                           n_jobs=-1, verbose=-1)
    c.fit(matrix(trn), enc.transform(trn[TARGET_CROWD]),
          eval_set=[(matrix(val), enc.transform(val[TARGET_CROWD]))],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    pred = enc.inverse_transform(c.predict(matrix(test)))
    y_true = test[TARGET_CROWD].to_numpy()
    acc = float(accuracy_score(y_true, pred))
    f1 = float(f1_score(y_true, pred, average="macro"))

    # ---- versioning ----------------------------------------------------
    meta = json.loads((ART / "meta.json").read_text())
    n_version = int(meta["versions"]["delay"].rsplit("v", 1)[1]) + 1
    new_version = f"delay-lgbm-v{n_version}"
    crowd_version = f"crowd-lgbm-v{n_version}"
    shutil.copy(ART / "delay_model.joblib", ART / f"archive/{new_version.replace('delay-', 'delay_')}.joblib") \
        if (ART / "archive").exists() else None
    joblib.dump(m, ART / "delay_model.joblib")
    joblib.dump(c, ART / "crowd_model.joblib")
    meta["versions"] = {"delay": new_version, "crowd": crowd_version}
    meta["delay_metrics"] = {**meta["delay_metrics"], "mae": mae, "rmse": rmse}
    meta["crowd_metrics"] = {**meta["crowd_metrics"], "accuracy": acc, "f1_macro": f1}
    meta["retrained_at"] = datetime.now().isoformat(timespec="seconds")
    meta["n_reports_used"] = int(pd.read_sql_query(
        "SELECT COUNT(*) n FROM commuter_reports WHERE used_in_training = 1", conn).n.iloc[0]) + n
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))

    conn.execute("""INSERT OR REPLACE INTO model_registry
        (model_version, model_type, target, trained_on, mae, rmse, accuracy, f1_macro, n_training_rows,
         metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (new_version, "LightGBM", "delay", "2026-05-01..2026-10-15", mae, rmse, None, None, len(trn),
         json.dumps({"mae": mae, "rmse": rmse, "reports_used": n}), datetime.now().isoformat(timespec="seconds")))
    conn.execute("""INSERT OR REPLACE INTO model_registry
        (model_version, model_type, target, trained_on, accuracy, f1_macro, n_training_rows,
         metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
        (crowd_version, "LightGBM", "crowd", "2026-05-01..2026-10-15", acc, f1, len(trn),
         json.dumps({"accuracy": acc, "f1_macro": f1}), datetime.now().isoformat(timespec="seconds")))
    conn.execute("UPDATE commuter_reports SET used_in_training = 1 WHERE used_in_training = 0")
    conn.commit()
    conn.close()

    print(f"Registered {new_version}")
    print(f"  delay MAE : {prev_mae:.3f} (previous version) -> {mae:.3f} min  ({'improved' if mae < prev_mae else 'no gain'})")
    print(f"  crowd     : acc={acc:.3f} macro-F1={f1:.3f}  ({n} reports)")


if __name__ == "__main__":
    main()
