"""
Stage 1.4 - SYNTHETIC trip logs for Hyderabad (delay + crowd).

Why synthetic?
--------------
TSRTC does not publish historical delay or occupancy data. What we *do* have is
real: routes, stops, coordinates, timetables (GTFS), hourly weather (Open-Meteo)
and the holiday/festival calendar. The delay and crowd observations are therefore
simulated with a documented, calibrated generative model. They are never presented
as measured data anywhere in the product (see README, "Data provenance").

What is modelled (and why it is plausible)
------------------------------------------
Delay (minutes at each stop)
    departure_delay ~ Gamma(mean = base_route * peak(h) * weather * day * noise)
    each segment adds    max(0, N(mu_seg, sd_seg))  where mu_seg grows with
        - congestion profile of the hour (8-10 and 17-20 are Hyderabad's peaks)
        - rain intensity (drainage flooding on arterial roads)
        - distance along the route (stop_order / n_stops)
    buses also *recover* time between stops (mean reversion toward the timetable)
    ~1.2% of trips suffer an incident (breakdown / accident) -> +20..60 min,
        injected at a random stop and carried to the end of the trip.

Crowd (0-100 occupancy score -> Empty / Moderate / Packed)
    demand = route_demand * time_profile(h, direction) * (1 + college_zone)
             * (1 + office_zone) * weather_factor * day_factor * event_factor * noise
    morning trips towards the city centre and evening trips away from it are fuller.

The parameters are chosen so the dataset matches the order of magnitude reported
for Indian city buses (typical median delay of a few minutes, p90 around 12-15
minutes, roughly 30% of peak trips "Packed").

Output: data/processed/trip_logs.csv.gz  (~2.4M rows, 14 routes, 213 days)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
SEED = 42

START, END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-12-03")
TRIPS_PER_DIRECTION_PER_DAY = 12  # sampled from the real timetable

# route_id: (departure base delay min, per-segment delay growth, baseline demand 0-1)
ROUTE_PARAMS = {
    "219":  (3.0, 0.18, 0.92), "300":  (3.5, 0.20, 0.95), "10H":  (2.5, 0.15, 0.88),
    "8A":   (3.0, 0.22, 0.90), "216":  (2.5, 0.15, 0.82), "279":  (5.0, 0.15, 0.70),
    "290U": (4.0, 0.14, 0.75), "195W": (1.8, 0.10, 0.80), "47L":  (2.8, 0.16, 0.84),
    "49M":  (2.6, 0.16, 0.90), "16A":  (3.2, 0.18, 0.86), "113M": (3.4, 0.19, 0.92),
    "127K": (2.4, 0.14, 0.86), "5K":   (2.6, 0.17, 0.88),
}
# hours when Hyderabad roads are worst (office + college + school traffic)
PEAK_WEIGHT = {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.45, 4: 0.45, 5: 0.55, 6: 0.7, 7: 1.2, 8: 1.8, 9: 1.9, 10: 1.5, 11: 1.1, 12: 0.95, 13: 0.9,
               14: 0.9, 15: 1.0, 16: 1.2, 17: 1.8, 18: 2.0, 19: 1.8, 20: 1.4,
               21: 0.95, 22: 0.6, 23: 0.45}
WEEKDAY_DELAY = {0: 1.15, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.18, 5: 0.85, 6: 0.75}  # Mon/Fri worst
WEEKDAY_DEMAND = {0: 1.10, 1: 1.0, 2: 1.0, 3: 1.02, 4: 1.12, 5: 0.80, 6: 0.62}


def weather_factor(rain: float) -> float:
    """Rain slows buses (and squeezes more people under one roof)."""
    if rain <= 0.2:
        return 1.0
    if rain <= 2:
        return 1.22
    if rain <= 8:
        return 1.45
    return 1.70


def load_inputs():
    routes = pd.read_csv(P / "routes.csv", dtype={"route_id": str})
    stops = pd.read_csv(P / "stops.csv", dtype={"stop_id": str})
    rs = pd.read_csv(P / "route_stops.csv", dtype={"route_id": str, "stop_id": str})
    sched = pd.read_csv(P / "schedules.csv", dtype={"route_id": str})
    weather = pd.read_csv(ROOT / "data" / "raw" / "weather_hourly.csv", parse_dates=["datetime"])
    events = pd.read_csv(P / "events.csv", parse_dates=["date"])
    return routes, stops, rs, sched, weather, events


def build_trip_skeleton(sched: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Sample TRIPS_PER_DIRECTION_PER_DAY real departures per route/direction/day."""
    days = pd.date_range(START, END, freq="D")
    sched = sched.copy()
    sched["hour"] = sched.depart_min // 60
    # guarantee a few peak-hour departures in every sample: stratify by period
    sched["stratum"] = pd.cut(sched.hour, [-1, 9, 16, 23], labels=["am_peak", "midday", "pm_peak"])
    out = []
    for (rid, did), g in sched.groupby(["route_id", "direction_id"]):
        for day in days:
            picks = []
            for _, sub in g.groupby("stratum", observed=True):
                if sub.empty:
                    continue
                k = min(len(sub), TRIPS_PER_DIRECTION_PER_DAY // 3)
                picks.extend(rng.choice(sub.schedule_id.values, size=k, replace=False).tolist())
            sel = g[g.schedule_id.isin(picks)]
            out.append(pd.DataFrame({
                "route_id": rid, "direction": int(did), "date": day,
                "schedule_id": sel.schedule_id.values, "sched_dep_min": sel.depart_min.values,
            }))
    trips = pd.concat(out, ignore_index=True)
    trips["trip_id"] = (trips.route_id + "-" + trips.direction.astype(str) + "-"
                        + trips.date.dt.strftime("%Y%m%d") + "-" + trips.sched_dep_min.astype(str))
    return trips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=0, help="limit to the first N days (calibration)")
    ap.add_argument("--dep-scale", type=float, default=0.55)
    ap.add_argument("--seg-scale", type=float, default=1.05)
    ap.add_argument("--crowd-scale", type=float, default=88.0)
    ap.add_argument("--save", action="store_true", help="write data/processed/trip_logs.csv.gz")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    routes, stops, rs, sched, weather, events = load_inputs()

    print("Sampling real scheduled departures ...")
    trips = build_trip_skeleton(sched, rng)
    if args.days:
        trips = trips[trips.date < START + pd.Timedelta(days=args.days)]
    print(f"  {len(trips):,} trips over {trips.date.nunique()} days")

    # ---------------- calendar / weather context ----------------
    holidays_set = set(events[events.type == "holiday"].date.dt.date.astype(str))
    event_impact = (events.groupby(events.date.dt.date.astype(str))["impact_level"].max().to_dict())
    festival_impact = (events[events.type.isin(["festival", "event"])]
                       .groupby(events.date.dt.date.astype(str))["impact_level"].max().to_dict())
    exam_impact = (events[events.type == "exam"].groupby(events.date.dt.date.astype(str))["impact_level"]
                   .max().to_dict())

    rain_by = {(d.date().isoformat(), h): r for d, h, r in zip(weather.datetime, weather.hour, weather.rainfall_mm)}
    temp_by = {(d.date().isoformat(), h): t for d, h, t in zip(weather.datetime, weather.hour, weather.temperature_c)}

    # ---------------- expand trips to stop level ----------------
    print("Expanding to stop level ...")
    trips["dow"] = trips.date.dt.day_of_week
    trips["date_s"] = trips.date.dt.strftime("%Y-%m-%d")
    trips["is_holiday"] = trips.date_s.isin(holidays_set).astype(int)
    trips["event_impact"] = trips.date_s.map(event_impact).fillna(0).astype(int)
    trips["festival_impact"] = trips.date_s.map(festival_impact).fillna(0).astype(int)
    trips["exam_impact"] = trips.date_s.map(exam_impact).fillna(0).astype(int)

    base, growth, demand = zip(*[ROUTE_PARAMS[r] for r in routes.route_id])
    rp = pd.DataFrame({"route_id": routes.route_id, "base_delay": base,
                       "growth": growth, "demand": demand})
    trips = trips.merge(rp, on="route_id")
    n_stops = rs.groupby(["route_id", "direction"]).size().rename("n_stops").reset_index()
    trips = trips.merge(n_stops, on=["route_id", "direction"])

    df = trips.merge(rs[["route_id", "direction", "stop_id", "stop_order", "scheduled_offset_min"]],
                     on=["route_id", "direction"], how="left")
    df = df.sort_values(["trip_id", "stop_order"], kind="stable").reset_index(drop=True)
    print(f"  {len(df):,} stop-level rows")

    # ---------------- delay model ----------------
    sched_stop_min = df.sched_dep_min + df.scheduled_offset_min
    # clock time at this stop; trips that run past midnight roll into the next day
    sched_dt = df.date + pd.to_timedelta(sched_stop_min, unit="m")
    hour = sched_dt.dt.hour.values
    clock_date = sched_dt.dt.strftime("%Y-%m-%d").values
    df["scheduled_min"] = sched_stop_min
    df["hour"] = hour
    peak = np.array([PEAK_WEIGHT.get(h, 0.8) for h in hour])
    rain = np.array([rain_by.get((d, h), 0.0) for d, h in zip(clock_date, hour)])
    temp = np.array([temp_by.get((d, h), 28.0) for d, h in zip(clock_date, hour)])
    df["rainfall_mm"] = np.round(rain, 2)
    df["temperature_c"] = np.round(temp, 1)

    wf = np.array([weather_factor(r) for r in rain])
    dow_factor = df.dow.map(WEEKDAY_DELAY).values
    hol_factor = np.where(df.is_holiday == 1, 0.55, 1.0)
    fest_factor = 1 + 0.06 * df.festival_impact.values
    exam_factor = 1 + 0.05 * df.exam_impact.values

    # departure delay (trip level, drawn once)
    dep = rng.gamma(shape=2.0, scale=1.0, size=len(df))
    df["dep_delay"] = dep * (df.base_delay.values * peak * wf * dow_factor * hol_factor * fest_factor) / 2.0 * args.dep_scale

    # per-segment increments
    seg_pos = df.stop_order.values / df.n_stops.values
    mu_seg = (0.55 + 1.6 * seg_pos) * peak * wf * df.growth.values * 1.6 * args.seg_scale * dow_factor * hol_factor * fest_factor
    inc = rng.normal(mu_seg, 0.9).clip(0, None)
    # mean reversion: buses sometimes catch green waves and recover a bit
    recovery = rng.exponential(0.35, size=len(df))

    df["_inc"] = inc - recovery
    df["_start"] = df.groupby("trip_id", sort=False).cumcount() == 0
    df.loc[df._start, "_inc"] = 0.0
    cum = df.groupby("trip_id", sort=False)["_inc"].cumsum()
    delay = df.dep_delay.values + cum.values

    # rare incidents (breakdowns, accidents, protests)
    trip_ids = df.trip_id.unique()
    incident_trips = rng.choice(trip_ids, size=int(0.012 * len(trip_ids)), replace=False)
    incident_start = dict(zip(incident_trips, rng.integers(2, 12, size=len(incident_trips))))
    incident_size = dict(zip(incident_trips, rng.uniform(20, 60, size=len(incident_trips))))
    pos = df.groupby("trip_id", sort=False).cumcount()
    starts = df.trip_id.map(incident_start).fillna(10_000)
    sizes = df.trip_id.map(incident_size).fillna(0)
    delay = delay + np.where(pos.values >= starts.values, sizes.values, 0.0)

    df["delay_min"] = np.clip(delay, -3.0, 95.0).round(1)
    df["actual_min"] = (df.scheduled_min + df.delay_min).round(1)

    # ---------------- crowd model ----------------
    h = df.hour.values
    time_profile = np.select(
        [(h >= 7) & (h <= 10), (h >= 17) & (h <= 20), (h >= 11) & (h <= 16), (h >= 21)],
        [1.35, 1.40, 0.80, 0.45], default=0.55)
    # direction 0 = away from the feed's origin, 1 = the reverse. Morning trips
    # heading *into* the city (direction 1 by convention here) are fuller.
    dir_factor = np.where((h < 12) & (df.direction.values == 1), 1.18,
                          np.where((h >= 16) & (df.direction.values == 0), 1.15, 0.95))
    college = stops.set_index("stop_id")[["near_colleges", "near_offices"]]
    nc = df.stop_id.map(college.near_colleges).fillna(0).values
    no = df.stop_id.map(college.near_offices).fillna(0).values
    zone = 1 + 0.10 * np.minimum(nc, 3) + 0.06 * np.minimum(no, 3)
    wf_crowd = 1 + 0.35 * np.clip(rain / 5, 0, 1)
    crowd_dem = (df.demand.values * 0.78 * time_profile * dir_factor * zone * wf_crowd
                 * df.dow.map(WEEKDAY_DEMAND).values
                 * np.where(df.is_holiday == 1, 0.72, 1.0)
                 * (1 + 0.10 * df.festival_impact.values)
                 * (1 + 0.07 * df.exam_impact.values))
    noise = rng.normal(0, 0.11, size=len(df))
    score = np.clip(crowd_dem * args.crowd_scale * np.exp(noise), 2, 99)
    df["crowd_score"] = np.round(score, 1)
    df["crowd_level"] = np.select([score < 35, score < 70], ["Empty", "Moderate"], default="Packed")

    # ---------------- final shape ----------------
    st = stops.set_index("stop_id")
    df["stop_name"] = df.stop_id.map(st.name)
    df["area"] = df.stop_id.map(st.area)
    df["scheduled_time"] = sched_dt
    df["actual_time"] = (df.date + pd.to_timedelta(df.actual_min, unit="m"))
    df["source"] = "simulated"

    out = df[["trip_id", "route_id", "direction", "stop_id", "stop_name", "stop_order", "date",
              "scheduled_time", "actual_time", "delay_min", "crowd_level", "crowd_score",
              "hour", "dow", "rainfall_mm", "temperature_c", "is_holiday",
              "festival_impact", "exam_impact", "source"]]
    out["date"] = out.date.dt.strftime("%Y-%m-%d")
    out["scheduled_time"] = out.scheduled_time.dt.strftime("%Y-%m-%d %H:%M")
    out["actual_time"] = out.actual_time.dt.strftime("%Y-%m-%d %H:%M")
    if args.save:
        out.to_csv(P / "trip_logs.csv.gz", index=False, compression="gzip")

    # ---------------- sanity report ----------------
    print("\nSanity check")
    print(f"  delay  mean={out.delay_min.mean():.2f}  median={out.delay_min.median():.1f}  "
          f"p90={out.delay_min.quantile(.9):.1f}  p99={out.delay_min.quantile(.99):.1f}")
    print(f"  on-time share (<=2 min): {(out.delay_min <= 2).mean():.1%}")
    print(f"  crowd  {out.crowd_level.value_counts(normalize=True).round(3).to_dict()}")
    print(f"  rows   {len(out):,}  trips={out.trip_id.nunique():,}")


if __name__ == "__main__":
    main()
