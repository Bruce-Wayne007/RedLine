# RedLine Hyderabad — Data Dictionary

Every column in `data/redline.db` is listed below with its type, constraints, an example value and its **provenance**:

- **REAL** — comes from TGSRTC's official GTFS feed (routes, stops, coordinates, timetables), Open-Meteo (weather) or the published holiday calendar.
- **DERIVED** — computed from real data (distances, offsets, calendar flags).
- **SIMULATED** — produced by the documented generative model in `scripts/generate_trip_logs.py`. Never presented as measured data.
- **USER** — written by the application at runtime.

The diagram is in [`docs/erd.png`](erd.png), the DDL in [`database/schema.sql`](../database/schema.sql).

---

## routes

One row per covered TGSRTC route (14 routes).

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| route_id | TEXT | PK | `219` | REAL (GTFS `routes.route_id`) |
| route_number | TEXT | NOT NULL | `219` | REAL (GTFS `route_long_name`) |
| name | TEXT | NOT NULL | `Patancheruvu - Secunderabad` | REAL (GTFS endpoints) |
| start_stop | TEXT | NOT NULL | `Patancheruvu` | REAL (GTFS first stop of most trips) |
| end_stop | TEXT | NOT NULL | `Secunderabad` | REAL |
| type | TEXT | NOT NULL | `Metro Express` | DERIVED from GTFS `trip_short_name` (SILVER → Metro Express, MDN → Metro Deluxe…) |

## stops

One row per bus stop served by the 14 routes.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| stop_id | TEXT | PK | `RgqMpbyP` | REAL (GTFS `stops.stop_id`) |
| name | TEXT | NOT NULL | `Charminar` | REAL |
| latitude | REAL | NOT NULL, −90..90 | `17.3587` | REAL |
| longitude | REAL | NOT NULL, −180..180 | `78.4740` | REAL |
| area | TEXT | — | `Charminar` | REAL (GTFS `zone_id`, TGSRTC stores the locality there) |
| near_colleges | INTEGER | NOT NULL ≥ 0 | `2` | DERIVED — number of curated campuses within 1.5 km |
| near_offices | INTEGER | NOT NULL ≥ 0 | `3` | DERIVED — number of curated office hubs within 1.5 km |

## route_stops

The ordered stop sequence for each route and direction, with the timetable offset.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| route_id | TEXT | PK part, FK → routes | `219` | REAL |
| direction | INTEGER | PK part, 0 or 1 | `0` | REAL (GTFS `direction_id`) |
| stop_order | INTEGER | PK part, 1..n | `7` | REAL (sequence in the canonical trip) |
| stop_id | TEXT | FK → stops | `WnogEKf8` | REAL |
| scheduled_offset_min | INTEGER | NOT NULL | `24` | DERIVED — minutes between trip departure and this stop's scheduled departure |

## schedules

Real scheduled departures (one per route/direction/minute).

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| schedule_id | TEXT | PK | `219-0-0815` | DERIVED (`route-direction-HHMM`) |
| route_id | TEXT | FK → routes | `219` | REAL |
| direction_id | INTEGER | 0 or 1 | `0` | REAL |
| departure_time | TEXT | `HH:MM` | `08:15` | REAL (GTFS first-stop departure) |
| depart_min | INTEGER | NOT NULL | `495` | DERIVED (minutes after midnight) |
| day_type | TEXT | NOT NULL | `daily` | REAL — the TGSRTC feed runs one all-week pattern, so every departure is `daily`; weekend/holiday effects are modelled on the demand side instead of inventing a timetable |

## trip_logs

The core observation table: one row per bus trip per stop. ~1.95 M rows over 213 days.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| log_id | INTEGER | PK | `1204` | — |
| trip_id | TEXT | NOT NULL | `219-0-20260504-495` | DERIVED (route-direction-date-departure) |
| route_id | TEXT | FK → routes | `219` | REAL |
| direction | INTEGER | NOT NULL | `0` | REAL |
| stop_id | TEXT | FK → stops | `WnogEKf8` | REAL |
| stop_order | INTEGER | NOT NULL | `7` | REAL |
| date | TEXT | NOT NULL | `2026-05-04` | REAL (service date) |
| scheduled_time | TEXT | NOT NULL | `2026-05-04 08:39` | REAL (timetable) |
| actual_time | TEXT | NOT NULL | `2026-05-04 08:52` | SIMULATED = scheduled + delay |
| delay_min | REAL | NOT NULL | `13.0` | SIMULATED |
| crowd_level | TEXT | Empty / Moderate / Packed | `Packed` | SIMULATED (from `crowd_score`) |
| crowd_score | REAL | 0..100 | `82.4` | SIMULATED — occupancy index |
| hour | INTEGER | NOT NULL | `8` | DERIVED (clock hour at the stop) |
| dow | INTEGER | 0=Mon | `0` | DERIVED |
| rainfall_mm | REAL | NOT NULL | `0.6` | REAL (Open-Meteo, hourly) |
| temperature_c | REAL | — | `31.2` | REAL (Open-Meteo) |
| is_holiday | INTEGER | 0/1 | `0` | REAL (holiday calendar) |
| source | TEXT | simulated/commuter/official | `simulated` | — |

## weather

Hourly observed weather for Hyderabad (Open-Meteo ERA5 reanalysis), 2026-05-01 → 2026-11-29.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| date | TEXT | PK part | `2026-07-14` | REAL |
| hour | INTEGER | PK part, 0..23 | `18` | REAL |
| rainfall_mm | REAL | NOT NULL ≥ 0 | `4.2` | REAL |
| temperature_c | REAL | — | `27.9` | REAL |
| condition | TEXT | — | `Rain` | REAL (WMO code → label) |

## events

Holidays, festivals, exam seasons and city events.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| event_id | INTEGER | PK | `12` | — |
| date | TEXT | NOT NULL | `2026-07-19` | REAL |
| name | TEXT | NOT NULL | `Bonalu - Secunderabad Mahakali temple` | REAL |
| type | TEXT | holiday / festival / exam / event | `festival` | REAL |
| impact_level | INTEGER | 0..3 | `3` | CURATED — 3 = major disruption/crowding |

## commuter_reports

Crowd-sourced reports submitted through the app (the feedback loop).

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| report_id | INTEGER | PK | `1` | — |
| route_id | TEXT | FK → routes | `300` | USER |
| stop_id | TEXT | FK → stops, nullable | `RgqMpbyP` | USER |
| timestamp | TEXT | NOT NULL | `2026-12-04 08:42` | USER |
| reported_delay | INTEGER | 0..180 | `9` | USER |
| reported_crowd | TEXT | Empty / Moderate / Packed | `Moderate` | USER |
| user_note | TEXT | ≤ 240 chars | `Rain, slow at Koti` | USER |
| used_in_training | INTEGER | 0/1 | `0` | SYSTEM — flips to 1 when a retrain consumes it |
| created_at | TEXT | default now | `2026-12-04 08:42:11` | SYSTEM |

## predictions

Audit log of every prediction the API serves (useful for monitoring drift).

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| prediction_id | INTEGER | PK | `51` | — |
| route_id | TEXT | FK → routes | `219` | — |
| stop_id | TEXT | FK → stops | `WnogEKf8` | — |
| target_time | TEXT | NOT NULL | `2026-12-04 18:30` | — |
| predicted_delay | REAL | NOT NULL | `11.2` | MODEL |
| predicted_low | REAL | — | `7.0` | MODEL (10th percentile) |
| predicted_high | REAL | — | `16.1` | MODEL (90th percentile) |
| predicted_crowd | TEXT | NOT NULL | `Packed` | MODEL |
| confidence | REAL | 0..1 | `0.74` | MODEL |
| model_version | TEXT | NOT NULL | `delay-lgbm-v1` | — |
| created_at | TEXT | default now | `2026-12-04 18:20:03` | SYSTEM |

## model_registry

One row per trained model version, written by the training script.

| Column | Type | Constraints | Example | Provenance |
|---|---|---|---|---|
| model_version | TEXT | PK | `delay-lgbm-v2` | — |
| model_type | TEXT | NOT NULL | `LightGBM` | — |
| target | TEXT | delay / crowd | `delay` | — |
| trained_on | TEXT | NOT NULL | `2026-05-01..2026-10-15` | — |
| mae | REAL | — | `3.42` | EVALUATION (test split) |
| rmse | REAL | — | `6.01` | EVALUATION |
| accuracy | REAL | — | `0.71` | EVALUATION (crowd model) |
| f1_macro | REAL | — | `0.69` | EVALUATION (crowd model) |
| n_training_rows | INTEGER | — | `1,340,000` | — |
| metrics_json | TEXT | — | `{"per_class": {...}}` | EVALUATION |
| created_at | TEXT | default now | `2026-12-04 18:05` | SYSTEM |

---

## Indexes

| Index | Table | Purpose |
|---|---|---|
| idx_trip_logs_route_stop_time | trip_logs | prediction features, lag lookups |
| idx_trip_logs_date | trip_logs | date-window filters (train/test split) |
| idx_trip_logs_route_date | trip_logs | route history endpoint |
| idx_trip_logs_hour | trip_logs | insights aggregations |
| idx_reports_route_time | commuter_reports | latest reports per route |
| idx_predictions_created | predictions | monitoring / cleanup |
| idx_schedules_route | schedules | timetable lookups |
| idx_route_stops_stop | route_stops | reverse stop → route lookup |

## Analytical views

| View | Returns |
|---|---|
| v_delay_by_hour | avg delay and crowd per clock hour |
| v_delay_by_weather | avg delay/crowd per rain bucket (dry, light, rain, heavy) |
| v_route_stats | per-route observations, avg delay, avg crowd, % packed |
| v_weekly_heatmap | day-of-week × hour matrix of avg delay and crowd |
