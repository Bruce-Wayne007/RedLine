"""
Stage 7.2 - Model evaluation report.

Loads the registered artifacts, rebuilds the held-out test window, and writes:
    docs/model_report.md        (metrics, error analysis, limitations)
    docs/charts/*.png           (model comparison, calibration, confusion matrix,
                                 SHAP importance, error by hour, residuals)

Usage: python ml/evaluate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

from features import CROWD_CLASSES, DB, TARGET_CROWD, TARGET_DELAY, build_training_frame, connect

ROOT = Path(__file__).resolve().parents[1]
ART = Path(__file__).resolve().parent / "artifacts"
CHARTS = ROOT / "docs" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

RED, LIGHT_RED, GREY, BG = "#E10600", "#FF6B6B", "#9A9A9A", "#141414"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": "#FFFFFF", "axes.labelcolor": "#CCCCCC", "xtick.color": "#AAAAAA",
    "ytick.color": "#AAAAAA", "axes.edgecolor": "#333333", "font.size": 10,
    "axes.grid": True, "grid.color": "#242424", "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=140)
    plt.close(fig)
    return f"charts/{name}"


def main() -> None:
    meta = json.loads((ART / "meta.json").read_text())
    metrics = json.loads((ART / "metrics.json").read_text())
    feats = meta["features"]

    delay = joblib.load(ART / "delay_model.joblib")
    crowd = joblib.load(ART / "crowd_model.joblib")
    q10 = joblib.load(ART / "delay_q10.joblib")
    q90 = joblib.load(ART / "delay_q90.joblib")

    conn = connect(DB)
    df, _ = build_training_frame(conn, "2026-05-01", "2026-12-03")
    df["scheduled_time"] = df["scheduled_time"].astype(str)
    conn.close()
    test = df[df.date >= "2026-10-16"].copy()
    X = test[feats].astype("float32")

    y = test[TARGET_DELAY].to_numpy()
    pred = delay.predict(X)
    lo, hi = q10.predict(X), q90.predict(X)
    res = y - pred

    enc = LabelEncoder().fit(CROWD_CLASSES)
    crowd_pred = crowd.predict(X)
    crowd_pred = enc.inverse_transform(crowd_pred) if crowd_pred.dtype.kind in "iu" else crowd_pred
    cm = confusion_matrix(test[TARGET_CROWD], crowd_pred, labels=CROWD_CLASSES)

    # ---------------- charts ----------------
    imgs = {}

    # 1. model comparison
    dm, cmm = metrics["delay"], metrics["crowd"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = list(dm)
    axes[0].bar(names, [dm[n]["mae"] for n in names], color=RED, width=0.6)
    axes[0].set_title("Delay model - MAE (minutes, lower is better)")
    for i, n in enumerate(names):
        axes[0].text(i, dm[n]["mae"] + 0.05, f"{dm[n]['mae']:.2f}", ha="center", color="#fff")
    axes[0].tick_params(axis="x", rotation=20)
    cnames = list(cmm)
    axes[1].bar(cnames, [cmm[n]["f1_macro"] for n in cnames], color=RED, width=0.6)
    axes[1].set_title("Crowd model - macro F1 (higher is better)")
    axes[1].set_ylim(0, 1)
    for i, n in enumerate(cnames):
        axes[1].text(i, cmm[n]["f1_macro"] + 0.02, f"{cmm[n]['f1_macro']:.2f}", ha="center", color="#fff")
    axes[1].tick_params(axis="x", rotation=20)
    imgs["comparison"] = save(fig, "model_comparison.png")

    # 2. interval calibration
    cover = ((y >= lo) & (y <= hi)).mean()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(y, bins=60, range=(-5, 45), alpha=0.55, color=GREY, label="actual delay")
    ax.hist(pred, bins=60, range=(-5, 45), alpha=0.75, color=RED, label="predicted delay")
    ax.set_title(f"Predicted vs actual delay (80% interval covers {cover:.1%} of trips)")
    ax.set_xlabel("minutes"); ax.set_ylabel("trips"); ax.legend()
    imgs["calibration"] = save(fig, "calibration.png")

    # 3. confusion matrix
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Reds")
    ax.set_xticks(range(3), CROWD_CLASSES); ax.set_yticks(range(3), CROWD_CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="#fff" if cm[i, j] < cm.max() * 0.6 else "#000")
    ax.set_title("Crowd confusion matrix")
    imgs["confusion"] = save(fig, "confusion_matrix.png")

    # 4. SHAP importance
    shap_imp = list(metrics["shap_importance"].items())[:12]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([k for k, _ in shap_imp][::-1], [v for _, v in shap_imp][::-1], color=RED)
    ax.set_title("Mean |SHAP| - what moves the delay prediction")
    ax.set_xlabel("mean absolute contribution (minutes)")
    imgs["shap"] = save(fig, "shap_importance.png")

    # 5. error by hour
    test["pred"] = pred
    test["err"] = np.abs(res)
    by_hour = test.groupby("hour")["err"].mean()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(by_hour.index, by_hour.values, color=RED, linewidth=2, marker="o", markersize=4)
    ax.set_title("Mean absolute error by hour of day")
    ax.set_xlabel("hour"); ax.set_ylabel("MAE (min)"); ax.set_xticks(range(0, 24, 2))
    imgs["error_hour"] = save(fig, "error_by_hour.png")

    # 6. residuals
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(res, bins=80, range=(-30, 30), color=LIGHT_RED)
    ax.axvline(0, color="#fff", linewidth=1)
    ax.set_title(f"Residuals (actual - predicted), mean {res.mean():+.2f} min")
    ax.set_xlabel("minutes")
    imgs["residuals"] = save(fig, "residuals.png")

    # ---------------- error analysis ----------------
    worst_routes = (test.groupby("route_id")["err"].mean().sort_values(ascending=False))
    worst_stops = (test.groupby(["route_id", "stop_id"])["err"].mean().sort_values(ascending=False).head(5))
    heavy = test[test.rainfall_mm > 8]["err"].mean()
    dry = test[test.rainfall_mm <= 0.2]["err"].mean()

    # ---------------- markdown ----------------
    delay_rows = "\n".join(
        f"| {n} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['r2']:.3f} |" for n, m in dm.items())
    crowd_rows = "\n".join(
        f"| {n} | {m['accuracy']:.3f} | {m['f1_macro']:.3f} | {m['metrics_json'] if False else ''}"
        .rstrip("| ") + "|" for n, m in cmm.items())
    crowd_rows = "\n".join(
        f"| {n} | {m['accuracy']:.3f} | {m['f1_macro']:.3f} |" for n, m in cmm.items())
    per_class = cmm[metrics["best"]["crowd"]]["per_class"]
    per_class_rows = "\n".join(
        f"| {c} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |" for c, v in per_class.items())

    md = f"""# RedLine Hyderabad — Model Evaluation Report

Generated {meta['trained_at']} · models `{meta['versions']['delay']}` and `{meta['versions']['crowd']}`.

## Evaluation protocol

The split is **chronological, never shuffled**: the models were trained on
2026-05-01 → 2026-10-15 (with the last three weeks held back for early stopping)
and evaluated on **2026-10-16 → 2026-12-03**, a window they never saw. This mirrors
real use — you always predict the future from the past.

| Split | Rows | Window |
|---|---:|---|
| Train | {meta['n_train']:,} | 2026-05-01 → 2026-10-15 |
| Test | {meta['n_test']:,} | 2026-10-16 → 2026-12-03 |

Features (25): calendar (hour, weekday, month, holiday), weather (rain, temperature),
transit (route flags, direction, stop position, route length), demand context
(college/office density, festival/exam impact) and four **causal lag features**
(previous trip delay at the same stop, last-3 mean, 7-day route-hour baseline,
7-day route baseline). Lags use `shift(1)` so a row never sees its own target.

## Model A — delay regression

| Model | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
{delay_rows}

**Selected:** {metrics['best']['delay']} — MAE **{meta['delay_metrics']['mae']:.2f} min**, RMSE {meta['delay_metrics']['rmse']:.2f} min.

![Model comparison]({imgs['comparison']})

### Prediction interval

The 80% range comes from two LightGBM quantile regressors (α = 0.1 and 0.9).

- Empirical coverage on the test window: **{cover:.1%}** (target 80%)
- Average interval width: **{(hi - lo).mean():.1f} min**

![Calibration]({imgs['calibration']})

## Model B — crowd classification

| Model | Accuracy | Macro F1 |
|---|---:|---:|
{crowd_rows}

**Selected:** {metrics['best']['crowd']} — accuracy **{meta['crowd_metrics']['accuracy']:.1%}**, macro-F1 {meta['crowd_metrics']['f1_macro']:.2f}.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
{per_class_rows}

![Confusion matrix]({imgs['confusion']})

The model separates *Packed* trips well (they have strong signals: peak hour,
college corridors, rain). *Moderate* is the hardest class because it sits
between two clear regimes.

## What drives predictions

![SHAP importance]({imgs['shap']})

The top drivers are time of day, the causal lag features (a route that is already
late stays late), rain and stop position along the route. Route flags matter for
the long suburban corridors (279, 290U) and the congested central ones (300, 8A).

## Error analysis

- Mean absolute error rises to **{heavy:.2f} min** on heavy-rain hours (>{8} mm/h) versus **{dry:.2f} min** when dry.
- Hardest routes by MAE: {", ".join(f"{r} ({v:.1f} min)" for r, v in worst_routes.head(4).items())}.
- Hardest stop-level segments: {", ".join(f"{r}/{s} ({v:.1f} min)" for (r, s), v in worst_stops.items())}.
- Residual mean {res.mean():+.2f} min (slightly {"under" if res.mean() > 0 else "over"}-predicting), with a long right tail from simulated incidents (breakdowns), which are inherently unpredictable.

![Error by hour]({imgs['error_hour']})

![Residuals]({imgs['residuals']})

## Limitations

- Targets are **simulated**: TGSRTC does not publish delay or occupancy history.
  Metrics measure how well the models recover the generator's structure, not real-world accuracy.
- The generator is calibrated to plausible Indian city-bus behaviour (median delay
  ≈ 4.5 min, p90 ≈ 11.5 min, ~31% packed trips), but real TSRTC delays may differ.
- Incidents (1.2% of trips) are unpredictable by design, capping achievable accuracy.
- Timetables have minute granularity; the GTFS feed publishes a single all-week pattern.

## Reproducing

```bash
python scripts/fetch_weather.py && python scripts/build_static.py
python scripts/build_events.py && python scripts/generate_trip_logs.py --save
python database/seed.py
cd ml && python train.py && python evaluate.py
```
"""
    (ROOT / "docs" / "model_report.md").write_text(md)
    print(f"Wrote docs/model_report.md and {len(imgs)} charts")
    print(f"  coverage={cover:.3f}  MAE={mean_absolute_error(y, pred):.3f}  R2={r2_score(y, pred):.3f}")


if __name__ == "__main__":
    main()
