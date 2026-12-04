"""
Stage 1.2 - REAL static transit data for Hyderabad, derived from the official
TGSRTC GTFS feed (published by Open Data Telangana, mirrored by
github.com/reclaimchennai/India_GTFS -> telangana/hyderabad/bus.zip).

Input  : data/raw/gtfs/*.txt   (stops, routes, trips, stop_times, shapes)
Output : data/processed/routes.csv       - 14 selected routes with real endpoints
         data/processed/stops.csv        - real stops used by those routes (lat/lon)
         data/processed/route_stops.csv  - ordered stop sequence + scheduled offsets
         data/processed/schedules.csv    - real scheduled departures from GTFS
         data/processed/route_shapes.json- polylines for the Leaflet map
         data/processed/poi_proximity.csv- college/office density around each stop

Nothing here is synthetic: route numbers, stop names, coordinates and timetables
all come from the TGSRTC feed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GTFS = ROOT / "data" / "raw" / "gtfs"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 1. The 14 routes RedLine covers. Chosen for corridor diversity:
#    north-west (Patancheru/KPHB), IT corridor (Kondapur/Hitec City/Waverock),
#    central (Secunderabad/Koti/Mehdipatnam), east (Uppal/ECIL), old city
#    (Chandrayangutta) and south (Ibrahimpatnam/Hayathnagar).
# --------------------------------------------------------------------------
SELECTED_ROUTES = {
    "219": "Patancheruvu - Secunderabad",
    "300": "Uppal X Road - Mehdipatnam",
    "10H": "Kondapur - Secunderabad",
    "8A": "Secunderabad - Chandrayangutta",
    "216": "Lingampally - Koti",
    "279": "Ibrahimpatnam - JBS",
    "290U": "JBS - Hayathnagar",
    "195W": "Bachupally - Waverock",
    "47L": "Secunderabad - Manikonda",
    "49M": "Secunderabad - Mehdipatnam",
    "16A": "ECIL X Road - Secunderabad",
    "113M": "Mehdipatnam - Uppal",
    "127K": "Koti - Kondapur",
    "5K": "Mehdipatnam - Secunderabad",
}

# Curated anchors used to measure how "student-heavy" or "office-heavy" a stop is.
# Coordinates are the published locations of these campuses; they are used only
# to derive a distance-based indicator, never as trip data.
COLLEGES = {
    "JNTU Hyderabad": (17.4933, 78.3915), "CBIT Gandipet": (17.3916, 78.3193),
    "Osmania University": (17.4126, 78.5270), "IIIT Hyderabad": (17.4456, 78.3497),
    "University of Hyderabad": (17.4598, 78.3345), "BITS Pilani Hyderabad": (17.5410, 78.5730),
    "Vasavi College": (17.3985, 78.4067), "MGIT Gandipet": (17.3926, 78.3186),
    "NALSAR": (17.5451, 78.5432), "Sreenidhi Institute": (17.4594, 78.6667),
    "VNR VJIET": (17.5370, 78.3860), "MVSR Engineering": (17.3529, 78.5523),
    "G Narayanamma Institute": (17.4182, 78.4075), "St. Martins Engineering": (17.5189, 78.5020),
    "Koti Women's College": (17.3856, 78.4814), "Nizam College": (17.3985, 78.4756),
    "CBIT": (17.3916, 78.3193), "Anurag University": (17.4594, 78.5983),
    "CMR Engineering": (17.5590, 78.5005), "GITAM Hyderabad": (17.4406, 78.5855),
}
OFFICES = {
    "Hitec City / Cyber Towers": (17.4504, 78.3808), "Mindspace Madhapur": (17.4415, 78.3772),
    "Raheja Mindspace": (17.4415, 78.3772), "Waverock Financial District": (17.4176, 78.3400),
    "Salesforce Hyderabad": (17.4419, 78.3769), "Amazon Hyderabad": (17.4239, 78.3726),
    "Microsoft IDC Gachibowli": (17.4260, 78.3456), "Deloitte USI Gachibowli": (17.4179, 78.3465),
    "Infosys Pocharam": (17.4830, 78.7050), "TCS Adibatla": (17.2360, 78.5320),
    "Genpact Uppal": (17.4016, 78.5586), "Franklin Templeton Uppal": (17.4062, 78.5587),
    "JBS / Paradise Circle offices": (17.4470, 78.4940), "Begumpet business district": (17.4435, 78.4645),
    "Secunderabad Clock Tower offices": (17.4435, 78.5015), "Ameerpet coaching hub": (17.4374, 78.4487),
    "Kukatpally Housing Board (KPHB) offices": (17.4948, 78.3996), "Gachibowli DLF": (17.4400, 78.3400),
    "Nanakramguda offices": (17.4200, 78.3450), "Madhapur IT offices": (17.4480, 78.3915),
}
NEAR_RADIUS_KM = 1.5


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def service_type(short_name: str) -> str:
    """Infer TGSRTC service class from the trip short name (e.g. '219-SILVER-...')."""
    s = str(short_name).upper()
    if "SILVER" in s or "MEX" in s:
        return "Metro Express"
    if "AC" in s.split("-") or "VOLVO" in s:
        return "AC"
    if "MDN" in s or "DELUXE" in s:
        return "Metro Deluxe"
    if "SL" in s.split("-") or "SUPER LUX" in s:
        return "Super Luxury"
    if "EXPRESS" in s:
        return "Express"
    return "City Ordinary"


def hhmmss_to_min(t: str) -> int:
    """'HH:MM:SS' or 'HH:MM' (GTFS allows times past 24:00) -> minutes after midnight."""
    parts = [int(x) for x in str(t).split(":")]
    return parts[0] * 60 + parts[1]


def main() -> None:
    print("Loading GTFS ...")
    stops = pd.read_csv(GTFS / "stops.txt", dtype=str)
    routes = pd.read_csv(GTFS / "routes.txt", dtype=str)
    trips = pd.read_csv(GTFS / "trips.txt", dtype=str)
    st = pd.read_csv(GTFS / "stop_times.txt", dtype={"trip_id": str})
    shapes = pd.read_csv(GTFS / "shapes.txt", dtype={"shape_id": str})

    routes = routes[routes.route_id.isin(SELECTED_ROUTES)].copy()
    trips = trips[trips.route_id.isin(SELECTED_ROUTES)].copy()
    st = st[st.trip_id.isin(trips.trip_id)].sort_values(["trip_id", "stop_sequence"])
    print(f"  selected routes={len(routes)}, trips={len(trips):,}, stop_times={len(st):,}")

    # ---------------- routes ----------------
    route_rows = []
    for _, r in routes.iterrows():
        rt = trips[trips.route_id == r.route_id]
        # most common trip-short-name tells us the corridor and the service class
        short = rt.trip_short_name.dropna().mode()
        short = short.iloc[0] if len(short) else ""
        seq = st[st.trip_id.isin(rt.trip_id)]
        # canonical origin/destination = most frequent first/last stop of a trip
        firsts = seq.groupby("trip_id").first()["stop_id"].map(stops.set_index("stop_id").stop_name)
        lasts = seq.groupby("trip_id").last()["stop_id"].map(stops.set_index("stop_id").stop_name)
        route_rows.append({
            "route_id": r.route_id,
            "route_number": r.route_long_name,
            "name": SELECTED_ROUTES[r.route_id],
            "start_stop": firsts.mode().iloc[0],
            "end_stop": lasts.mode().iloc[0],
            "type": service_type(short),
            "trip_short_name": short,
            "total_trips_in_feed": len(rt),
        })
    routes_out = pd.DataFrame(route_rows).sort_values("route_id")
    routes_out.to_csv(OUT / "routes.csv", index=False)

    # ---------------- canonical stop sequence per route + direction ----------------
    st2 = st.merge(trips[["trip_id", "route_id", "direction_id"]], on="trip_id")
    st2["stop_sequence"] = st2["stop_sequence"].astype(int)
    st2 = st2.sort_values(["route_id", "direction_id", "trip_id", "stop_sequence"])

    # pick, for every route+direction, the stop pattern used by the most trips
    pattern_counts = (st2.groupby(["route_id", "direction_id", "trip_id"])["stop_id"]
                      .apply(tuple).reset_index(name="pattern"))
    canonical = (pattern_counts.groupby(["route_id", "direction_id", "pattern"]).size()
                 .reset_index(name="n").sort_values("n", ascending=False)
                 .drop_duplicates(["route_id", "direction_id"]))
    canonical_keys = {(r.route_id, r.direction_id, r.pattern) for r in canonical.itertuples()}

    route_stops_rows, route_shapes = [], {}
    stop_meta = stops.set_index("stop_id")
    for (rid, did), grp in st2.groupby(["route_id", "direction_id"]):
        key = [k for k in canonical_keys if k[0] == rid and k[1] == did][0]
        pattern = key[2]
        trip_id = grp[grp.stop_id.apply(lambda s: s in pattern)].trip_id.iloc[0]
        times = grp[grp.trip_id == trip_id].sort_values("stop_sequence")
        base = hhmmss_to_min(times.iloc[0].departure_time)
        for i, row in enumerate(times.itertuples(), start=1):
            route_stops_rows.append({
                "route_id": rid, "direction": int(did), "stop_id": row.stop_id,
                "stop_order": i,
                "scheduled_offset_min": hhmmss_to_min(row.departure_time) - base,
                "stop_lat": float(stop_meta.loc[row.stop_id, "stop_lat"]),
                "stop_lon": float(stop_meta.loc[row.stop_id, "stop_lon"]),
            })
    route_stops = pd.DataFrame(route_stops_rows)

    # stops table: every stop served by the 14 routes (real coordinates)
    used = sorted(route_stops.stop_id.unique())
    stops_out = stops[stops.stop_id.isin(used)][["stop_id", "stop_name", "stop_lat", "stop_lon", "stop_desc"]].copy()
    stops_out.columns = ["stop_id", "name", "latitude", "longitude", "description"]
    stops_out["latitude"] = stops_out.latitude.astype(float)
    stops_out["longitude"] = stops_out.longitude.astype(float)
    # "area" = GTFS stop zone (TGSRTC uses the neighbourhood name here)
    stops_out["area"] = stops[stops.stop_id.isin(used)]["zone_id"].fillna("Unknown").values
    stops_out["area"] = stops_out["area"].replace("", "Unknown")
    stops_out = stops_out.drop(columns=["description"])

    # ---------------- POI proximity (curated colleges / offices) ----------------
    def count_near(lat, lon, anchors):
        return sum(1 for (a, b) in anchors.values() if haversine(lat, lon, a, b) <= NEAR_RADIUS_KM)

    stops_out["near_colleges"] = [count_near(a, b, COLLEGES) for a, b in zip(stops_out.latitude, stops_out.longitude)]
    stops_out["near_offices"] = [count_near(a, b, OFFICES) for a, b in zip(stops_out.latitude, stops_out.longitude)]
    stops_out.to_csv(OUT / "stops.csv", index=False)
    pd.DataFrame([
        {"name": k, "type": "college", "latitude": v[0], "longitude": v[1]} for k, v in COLLEGES.items()
    ] + [
        {"name": k, "type": "office", "latitude": v[0], "longitude": v[1]} for k, v in OFFICES.items()
    ]).to_csv(OUT / "poi_anchors.csv", index=False)
    route_stops.drop(columns=["stop_lat", "stop_lon"]).to_csv(OUT / "route_stops.csv", index=False)

    # ---------------- schedules (real departures) ----------------
    first_dep = (st.sort_values(["trip_id", "stop_sequence"]).groupby("trip_id").first()
                 .reset_index()[["trip_id", "departure_time"]])
    sched = trips.merge(first_dep, on="trip_id")
    sched["departure_time"] = sched.departure_time.str.slice(0, 5)  # HH:MM
    sched["depart_min"] = sched.departure_time.apply(hhmmss_to_min)
    sched = sched.sort_values(["route_id", "direction_id", "depart_min"])
    sched["schedule_id"] = sched.apply(lambda r: f"{r.route_id}-{r.direction_id}-{r.departure_time.replace(':','')}", axis=1)
    # Several trips can leave in the same minute; for a timetable we only need one
    # departure slot per minute (and it keeps schedule_id unique).
    sched = sched.drop_duplicates(subset=["schedule_id"])
    schedules_out = sched[["schedule_id", "route_id", "direction_id", "departure_time", "depart_min"]].copy()
    # The TGSRTC feed runs one all-week service pattern (calendar MTWTFSS),
    # so every departure is labelled 'daily'. Day-type effects (weekend/holiday)
    # are modelled from the demand side, not invented in the timetable.
    schedules_out["day_type"] = "daily"
    schedules_out.to_csv(OUT / "schedules.csv", index=False)

    # ---------------- shapes for the map ----------------
    for rid in routes_out.route_id:
        sids = trips[trips.route_id == rid].shape_id.dropna().unique()
        if not len(sids):
            continue
        sid = pd.Series(trips[trips.route_id == rid].shape_id).mode().iloc[0]
        pts = shapes[shapes.shape_id == sid].sort_values("shape_pt_sequence")
        route_shapes[rid] = [[round(float(a), 5), round(float(b), 5)] for a, b in zip(pts.shape_pt_lat, pts.shape_pt_lon)]
    (OUT / "route_shapes.json").write_text(json.dumps(route_shapes))

    print(f"  routes={len(routes_out)}  stops={len(stops_out)}  route_stops={len(route_stops)}  schedules={len(schedules_out)}")
    print(routes_out[["route_id", "name", "type"]].to_string(index=False))


if __name__ == "__main__":
    main()
