"""
Stage 1.1 - REAL weather data for Hyderabad from Open-Meteo.

Source : https://open-meteo.com/  (ERA5 / ERA5-Land reanalysis, free, no API key)
Period : 2026-05-01 .. 2026-11-29  (the 7-month window covered by the trip logs)
Output : data/raw/weather_hourly.csv  (one row per hour)
         Columns: datetime, date, hour, rainfall_mm, temperature_c, weather_code, condition

This is genuine measured/reanalysed weather for Hyderabad, not synthetic data.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "weather_hourly.csv"

# Hyderabad city centre (Charminar / Tank Bund area)
LAT, LON = 17.3850, 78.4867
START, END = "2026-05-01", "2026-12-03"  # archive is available ~1 day behind today

# WMO weather interpretation codes -> human readable condition (Open-Meteo docs)
WMO = {
    0: "Clear", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing Rime Fog",
    51: "Light Drizzle", 53: "Drizzle", 55: "Dense Drizzle",
    56: "Light Freezing Drizzle", 57: "Dense Freezing Drizzle",
    61: "Light Rain", 63: "Rain", 65: "Heavy Rain",
    66: "Light Freezing Rain", 67: "Heavy Freezing Rain",
    71: "Light Snow", 73: "Snow", 75: "Heavy Snow", 77: "Snow Grains",
    80: "Light Showers", 81: "Showers", 82: "Violent Showers",
    85: "Snow Showers", 86: "Heavy Snow Showers",
    95: "Thunderstorm", 96: "Thunderstorm with Hail", 99: "Thunderstorm with Heavy Hail",
}


def fetch(start: str, end: str) -> dict:
    params = urllib.parse.urlencode({
        "latitude": LAT,
        "longitude": LON,
        "start_date": start,
        "end_date": end,
        "hourly": "temperature_2m,precipitation,weather_code",
        "timezone": "Asia/Kolkata",
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RedLine-Hyderabad/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read()
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:  # network hiccups are common with free APIs
            print(f"  attempt {attempt + 1} failed: {exc}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Open-Meteo archive API unreachable")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching REAL weather {START} -> {END} for Hyderabad ({LAT}, {LON}) ...")
    payload = fetch(START, END)

    h = payload["hourly"]
    df = pd.DataFrame({
        "datetime": pd.to_datetime(h["time"]),
        "temperature_c": h["temperature_2m"],
        "rainfall_mm": h["precipitation"],
        "weather_code": h["weather_code"],
    })
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0.0).clip(lower=0)
    df["date"] = df["datetime"].dt.date.astype(str)
    df["hour"] = df["datetime"].dt.hour
    df["condition"] = df["weather_code"].map(lambda c: WMO.get(int(c), "Unknown") if pd.notna(c) else "Unknown")

    df = df[["datetime", "date", "hour", "rainfall_mm", "temperature_c", "weather_code", "condition"]]
    df.to_csv(OUT, index=False)

    rainy_days = df.groupby("date")["rainfall_mm"].sum().gt(1).sum()
    print(f"Saved {len(df):,} hourly rows -> {OUT}")
    print(f"  date range        : {df['date'].min()} .. {df['date'].max()}")
    print(f"  mean temperature  : {df['temperature_c'].mean():.1f} C")
    print(f"  total rainfall    : {df['rainfall_mm'].sum():.0f} mm")
    print(f"  days with >1mm    : {rainy_days}")
    print(f"  most common cond. : {df['condition'].value_counts().idxmax()}")


if __name__ == "__main__":
    main()
