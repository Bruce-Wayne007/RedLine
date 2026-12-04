# RedLine Hyderabad — Model Evaluation Report

Generated 2026-12-04T14:08:58 · models `delay-lightgbm-v1` and `crowd-lightgbm-v1`.

## Evaluation protocol

The split is **chronological, never shuffled**: the models were trained on
2026-05-01 → 2026-10-15 (with the last three weeks held back for early stopping)
and evaluated on **2026-10-16 → 2026-12-03**, a window they never saw. This mirrors
real use — you always predict the future from the past.

| Split | Rows | Window |
|---|---:|---|
| Train | 1,342,404 | 2026-05-01 → 2026-10-15 |
| Test | 447,468 | 2026-10-16 → 2026-12-03 |

Features (25): calendar (hour, weekday, month, holiday), weather (rain, temperature),
transit (route flags, direction, stop position, route length), demand context
(college/office density, festival/exam impact) and four **causal lag features**
(previous trip delay at the same stop, last-3 mean, 7-day route-hour baseline,
7-day route baseline). Lags use `shift(1)` so a row never sees its own target.

## Model A — delay regression

| Model | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| LinearRegression | 3.042 | 5.467 | 0.216 |
| RandomForest | 2.981 | 5.433 | 0.226 |
| XGBoost | 2.867 | 5.360 | 0.246 |
| LightGBM | 2.863 | 5.361 | 0.246 |

**Selected:** LightGBM — MAE **2.86 min**, RMSE 5.36 min.

![Model comparison](charts/model_comparison.png)

### Prediction interval

The 80% range comes from two LightGBM quantile regressors (α = 0.1 and 0.9).

- Empirical coverage on the test window: **79.8%** (target 80%)
- Average interval width: **7.9 min**

![Calibration](charts/calibration.png)

## Model B — crowd classification

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| LogisticRegression | 0.615 | 0.591 |
| RandomForest | 0.878 | 0.880 |
| XGBoost | 0.892 | 0.894 |
| LightGBM | 0.893 | 0.895 |

**Selected:** LightGBM — accuracy **89.3%**, macro-F1 0.89.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Empty | 0.89 | 0.87 | 0.88 |
| Moderate | 0.87 | 0.88 | 0.87 |
| Packed | 0.94 | 0.92 | 0.93 |

![Confusion matrix](charts/confusion_matrix.png)

The model separates *Packed* trips well (they have strong signals: peak hour,
college corridors, rain). *Moderate* is the hardest class because it sits
between two clear regimes.

## What drives predictions

![SHAP importance](charts/shap_importance.png)

The top drivers are time of day, the causal lag features (a route that is already
late stays late), rain and stop position along the route. Route flags matter for
the long suburban corridors (279, 290U) and the congested central ones (300, 8A).

## Error analysis

- Mean absolute error rises to **nan min** on heavy-rain hours (>8 mm/h) versus **2.86 min** when dry.
- Hardest routes by MAE: 279 (3.4 min), 300 (3.3 min), 113M (3.2 min), 8A (2.9 min).
- Hardest stop-level segments: 300/hRpx46aJ (4.8 min), 279/Nm7fwnQL (4.7 min), 300/igXYuJJL (4.7 min), 279/ysfhkpHS (4.6 min), 300/xOUsyoa9 (4.6 min).
- Residual mean +0.02 min (slightly under-predicting), with a long right tail from simulated incidents (breakdowns), which are inherently unpredictable.

![Error by hour](charts/error_by_hour.png)

![Residuals](charts/residuals.png)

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
