"""
Stage 3.2 - Train, compare and register the RedLine models.

Model A - Delay (regression)      : Linear Regression -> Random Forest -> XGBoost -> LightGBM
Model B - Crowd (3-class)         : Logistic Regression -> Random Forest -> XGBoost -> LightGBM
Prediction interval               : LightGBM quantile regressors (p10 / p90)

Evaluation protocol
-------------------
* Chronological split (NO shuffle): train 2026-05-01..2026-10-15, test 2026-10-16..2026-12-03.
  This mimics reality: you always predict the future from the past.
* A validation slice (last 3 weeks of train) is used only for early stopping.
* Metrics: MAE, RMSE, R² for delay; accuracy, macro-F1, per-class P/R for crowd.

Artifacts
---------
ml/artifacts/delay_<model>.joblib, delay_q10/q90.joblib, crowd_<model>.joblib,
ml/artifacts/meta.json (feature list, encoders, versions, metrics),
ml/artifacts/metrics.json (full comparison + confusion matrices + SHAP importances),
rows in the `model_registry` table.

Usage: python ml/train.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from features import (CROWD_CLASSES, DB, TARGET_CROWD, TARGET_DELAY, build_training_frame,
                      connect, features_for, route_code_map)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:  # pragma: no cover
    HAS_LGB = False
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(exist_ok=True)

TRAIN_START, TRAIN_END = "2026-05-01", "2026-10-15"
TEST_START, TEST_END = "2026-10-16", "2026-12-03"


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def fit_delay_models(Xtr, ytr, Xva, yva, Xte, yte, quick: bool) -> dict:
    """Fit every candidate regressor, return metrics + fitted objects."""
    out = {}
    models = {}

    print("  [1/4] Linear Regression (baseline)")
    lin = make_pipeline(StandardScaler(), LinearRegression())
    lin.fit(Xtr, ytr)
    models["LinearRegression"] = lin

    print("  [2/4] Random Forest (400k-row sample: full-data RF is ~30x slower for <0.5% MAE gain)")
    idx = np.random.default_rng(42).choice(len(Xtr), size=min(400_000, len(Xtr)), replace=False)
    rf = RandomForestRegressor(n_estimators=120 if quick else 200, max_depth=18,
                               min_samples_leaf=8, n_jobs=-1, random_state=42)
    rf.fit(Xtr.iloc[idx], np.asarray(ytr)[idx])
    models["RandomForest"] = rf

    if HAS_XGB:
        print("  [3/4] XGBoost")
        xg = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=7,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                              early_stopping_rounds=50, random_state=42, n_jobs=-1)
        xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        models["XGBoost"] = xg
    if HAS_LGB:
        print("  [4/4] LightGBM")
        lg = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.04, num_leaves=63,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=42, n_jobs=-1,
 verbose=-1)
        lg.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1",
               callbacks=[lgb.early_stopping(60, verbose=False)])
        models["LightGBM"] = lg

    for name, m in models.items():
        pred = m.predict(Xte)
        out[name] = {"mae": float(mean_absolute_error(yte, pred)),
                     "rmse": rmse(yte, pred),
                     "r2": float(r2_score(yte, pred)),
                     "n_test": int(len(yte))}
        print(f"      {name:<17} MAE={out[name]['mae']:.3f}  RMSE={out[name]['rmse']:.3f}  R2={out[name]['r2']:.3f}")
    return {"metrics": out, "models": models}


def fit_quantiles(Xtr, ytr, Xva, yva, quick: bool) -> dict:
    """p10 / p90 LightGBM quantile models -> the app's 'likely range'."""
    qs = {}
    for alpha in (0.1, 0.9):
        print(f"  quantile alpha={alpha}")
        m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=800,
                              learning_rate=0.05, num_leaves=63, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=42, n_jobs=-1,
                              verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        qs[alpha] = m
    return qs


def fit_crowd_models(Xtr, ytr, Xva, yva, Xte, yte, quick: bool) -> dict:
    out, models = {}, {}
    # XGBoost requires 0..n-1 integer labels; decode back for reporting
    enc = LabelEncoder().fit(CROWD_CLASSES)
    ytr, yva, yte = enc.transform(ytr), enc.transform(yva), enc.transform(yte)
    print("  [1/3] Logistic Regression")
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, n_jobs=-1))
    lr.fit(Xtr, ytr)
    models["LogisticRegression"] = lr

    print("  [2/3] Random Forest (400k-row sample)")
    idx = np.random.default_rng(42).choice(len(Xtr), size=min(400_000, len(Xtr)), replace=False)
    rf = RandomForestClassifier(n_estimators=120 if quick else 200, max_depth=18,
                                min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf.fit(Xtr.iloc[idx], np.asarray(ytr)[idx])
    models["RandomForest"] = rf

    if HAS_XGB:
        print("  [3/3] XGBoost")
        xg = xgb.XGBClassifier(n_estimators=1200, learning_rate=0.05, max_depth=7,
                               subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                               early_stopping_rounds=50, random_state=42, n_jobs=-1)
        xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        models["XGBoost"] = xg
    if HAS_LGB:
        print("  [3/3] LightGBM")
        lg = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.04, num_leaves=63,
                                min_child_samples=40, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, random_state=42, n_jobs=-1,
 verbose=-1)
        lg.fit(Xtr, ytr, eval_set=[(Xva, yva)],
               callbacks=[lgb.early_stopping(60, verbose=False)])
        models["LightGBM"] = lg

    for name, m in models.items():
        pred = enc.inverse_transform(m.predict(Xte))
        y_true = enc.inverse_transform(yte)
        p, r, f, _ = precision_recall_fscore_support(y_true, pred, average=None, labels=CROWD_CLASSES,
                                                     zero_division=0)
        out[name] = {
            "accuracy": float(accuracy_score(y_true, pred)),
            "f1_macro": float(f1_score(y_true, pred, average="macro")),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                          for i, c in enumerate(CROWD_CLASSES)},
            "confusion_matrix": confusion_matrix(y_true, pred, labels=CROWD_CLASSES).tolist(),
            "n_test": int(len(yte)),
        }
        print(f"      {name:<17} acc={out[name]['accuracy']:.3f}  F1={out[name]['f1_macro']:.3f}")
    return {"metrics": out, "models": models}


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def shap_importance(model, X_sample: pd.DataFrame) -> dict:
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):  # some versions return one array per class
        sv = np.abs(np.stack(sv)).mean(axis=0)
    elif getattr(sv, "ndim", 2) == 3:
        sv = np.abs(sv).mean(axis=2)
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1]
    return {X_sample.columns[i]: float(imp[i]) for i in order}


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller forests (fast dev run)")
    ap.add_argument("--db", default=str(DB))
    args = ap.parse_args()

    t0 = time.time()
    conn = connect(args.db)
    df, attrs = build_training_frame(conn, TRAIN_START, TEST_END)
    df["scheduled_time"] = df["scheduled_time"].astype(str)
    df = df[df["crowd_level"].isin(CROWD_CLASSES)]
    FEATURES = features_for(route_code_map(conn))

    # chronological split - no shuffling anywhere
    train = df[df.date <= TRAIN_END]
    test = df[df.date >= TEST_START]
    val = train[train.date >= "2026-09-25"]
    trn = train[train.date < "2026-09-25"]
    print(f"  train={len(trn):,}  val={len(val):,}  test={len(test):,}")


    def matrix(frame):
        return frame[FEATURES].astype("float32")

    Xtr, ytr = matrix(trn), trn[TARGET_DELAY].astype("float32")
    Xva, yva = matrix(val), val[TARGET_DELAY].astype("float32")
    Xte, yte = matrix(test), test[TARGET_DELAY].astype("float32")

    # ---------------- Model A: delay ----------------
    print("\nModel A - delay regression")
    delay_res = fit_delay_models(Xtr, ytr, Xva, yva, Xte, yte, args.quick)
    best_delay = min(delay_res["metrics"], key=lambda k: delay_res["metrics"][k]["mae"])
    print(f"  -> best: {best_delay}")

    # ---------------- prediction interval ----------------
    print("\nPrediction interval (LightGBM quantiles)")
    qs = fit_quantiles(Xtr, ytr, Xva, yva, args.quick)
    lo, hi = qs[0.1].predict(Xte), qs[0.9].predict(Xte)
    coverage = float(((yte >= lo) & (yte <= hi)).mean())
    width = float((hi - lo).mean())
    print(f"  80% interval coverage={coverage:.3f}  avg width={width:.1f} min")

    # ---------------- Model B: crowd ----------------
    print("\nModel B - crowd classification")
    crowd_res = fit_crowd_models(Xtr, trn[TARGET_CROWD], Xva, val[TARGET_CROWD],
                                 Xte, test[TARGET_CROWD], args.quick)
    best_crowd = max(crowd_res["metrics"], key=lambda k: crowd_res["metrics"][k]["f1_macro"])
    print(f"  -> best: {best_crowd}")

    # ---------------- SHAP ----------------
    print("\nSHAP feature importance (delay model)")
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(Xte), size=min(3000, len(Xte)), replace=False)
    shap_imp = shap_importance(delay_res["models"][best_delay], Xte.iloc[sample_idx])
    for k, v in list(shap_imp.items())[:10]:
        print(f"    {k:<22} {v:.3f}")

    # ---------------- persist ----------------
    versions = {
        "delay": f"delay-{best_delay.lower()}-v1",
        "crowd": f"crowd-{best_crowd.lower()}-v1",
    }
    joblib.dump(delay_res["models"][best_delay], ART / "delay_model.joblib")
    joblib.dump(crowd_res["models"][best_crowd], ART / "crowd_model.joblib")
    joblib.dump(qs[0.1], ART / "delay_q10.joblib")
    joblib.dump(qs[0.9], ART / "delay_q90.joblib")

    meta = {
        "features": FEATURES, "crowd_classes": CROWD_CLASSES,
        "route_codes": {r: int(c) for r, c in
                        zip(*[pd.read_sql_query("SELECT route_id FROM routes ORDER BY route_id", conn).route_id,
                              range(len(attrs))])},
        "route_names": dict(zip(attrs.route_id, attrs.name)),
        "versions": versions, "best_delay_model": best_delay, "best_crowd_model": best_crowd,
        "trained_on": f"{TRAIN_START}..{TRAIN_END}", "trained_at": datetime.now().isoformat(timespec="seconds"),
        "delay_metrics": delay_res["metrics"][best_delay],
        "interval": {"coverage": coverage, "avg_width": width},
        "crowd_metrics": crowd_res["metrics"][best_crowd],
        "n_train": int(len(trn)), "n_test": int(len(test)),
    }
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))

    metrics = {
        "split": {"train": [TRAIN_START, TRAIN_END], "test": [TEST_START, TEST_END],
                  "n_train": int(len(trn)), "n_test": int(len(test))},
        "delay": delay_res["metrics"], "interval": {"coverage": coverage, "avg_width": width},
        "crowd": crowd_res["metrics"], "shap_importance": shap_imp,
        "best": {"delay": best_delay, "crowd": best_crowd},
        "versions": versions, "trained_at": meta["trained_at"],
    }
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------------- registry ----------------
    cur = conn.cursor()
    for name, m in delay_res["metrics"].items():
        cur.execute("""INSERT OR REPLACE INTO model_registry
            (model_version, model_type, target, trained_on, mae, rmse, n_training_rows, metrics_json, created_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (f"delay-{name.lower()}-v1", name, "delay", f"{TRAIN_START}..{TRAIN_END}",
             m["mae"], m["rmse"], int(len(trn)), json.dumps(m), datetime.now().isoformat(timespec="seconds")))
    for name, m in crowd_res["metrics"].items():
        cur.execute("""INSERT OR REPLACE INTO model_registry
            (model_version, model_type, target, trained_on, accuracy, f1_macro, n_training_rows, metrics_json, created_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (f"crowd-{name.lower()}-v1", name, "crowd", f"{TRAIN_START}..{TRAIN_END}",
             m["accuracy"], m["f1_macro"], int(len(trn)), json.dumps(m), datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    conn.close()

    print(f"\nDone in {time.time() - t0:.0f}s. Artifacts in {ART}")
    print(f"  delay : {best_delay}  MAE={meta['delay_metrics']['mae']:.2f} min  "
          f"80% interval covers {coverage:.0%} of trips")
    print(f"  crowd : {best_crowd}  accuracy={meta['crowd_metrics']['accuracy']:.1%}  "
          f"macro-F1={meta['crowd_metrics']['f1_macro']:.2f}")


if __name__ == "__main__":
    main()
