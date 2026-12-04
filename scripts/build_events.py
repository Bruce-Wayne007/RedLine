"""
Stage 1.3 - Holidays and events calendar for Hyderabad.

Two sources:
  1. National/state public holidays  -> `holidays` package (India, subdiv='TG'), REAL dates.
  2. Hyderabad-specific festivals, exam seasons and city events -> curated list below.

impact_level: 0 = none, 1 = minor (slightly lighter or busier), 2 = moderate, 3 = major.
For holidays the impact is *negative* on bus demand (offices/colleges closed);
for festivals and events it is *positive* (people travel to markets/temples/venues).
The sign is handled by the synthetic generator through `event_type`.

Output: data/processed/events.csv (date, name, type, impact_level)
"""
from __future__ import annotations

from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "events.csv"
START, END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-11-29")

# Hyderabad-specific calendar (dates follow the published 2026 festival calendar;
# ranges are the days that actually affect bus travel).
CURATED = [
    ("2026-05-01", "Buddha Purnima", "holiday", 2),
    ("2026-05-04", "TS EAMCET 2026 (exam day 1)", "exam", 3),
    ("2026-05-05", "TS EAMCET 2026 (exam day 2)", "exam", 3),
    ("2026-05-18", "OU / JNTUH summer semester exams begin", "exam", 2),
    ("2026-05-27", "Bakrid (Id-ul-Zuha)", "holiday", 3),
    ("2026-06-01", "Summer semester exams peak week", "exam", 2),
    ("2026-06-26", "Muharram procession (old city)", "festival", 3),
    ("2026-07-12", "Bonalu - first Sunday (Golconda/Laldarwaza)", "festival", 3),
    ("2026-07-19", "Bonalu - Secunderabad Mahakali temple", "festival", 3),
    ("2026-07-26", "Bonalu - old city processions", "festival", 3),
    ("2026-08-02", "Bonalu - Ashada Bonalu, Golconda", "festival", 3),
    ("2026-08-15", "Independence Day", "holiday", 3),
    ("2026-08-26", "Milad-un-Nabi", "holiday", 2),
    ("2026-08-28", "Raksha Bandhan shopping rush", "festival", 1),
    ("2026-09-04", "Janmashtami", "festival", 2),
    ("2026-09-14", "Ganesh Chaturthi - pandal installations", "festival", 3),
    ("2026-09-19", "Ganesh festival weekend crowds", "festival", 2),
    ("2026-09-24", "Ganesh Nimajjanam (immersion processions)", "festival", 3),
    ("2026-10-02", "Gandhi Jayanti", "holiday", 2),
    ("2026-10-10", "Bathukamma begins (flower festival)", "festival", 2),
    ("2026-10-16", "Bathukamma - Saddula Bathukamma", "festival", 3),
    ("2026-10-18", "Bathukamma procession, Tank Bund", "festival", 3),
    ("2026-10-20", "Dussehra", "holiday", 3),
    ("2026-11-01", "OU / JNTUH winter semester exams begin", "exam", 2),
    ("2026-11-08", "Diwali (Deepavali)", "holiday", 3),
    ("2026-11-09", "Diwali shopping rush - Begum Bazaar / Koti", "festival", 2),
    ("2026-11-14", "Children's Day - school trips", "event", 1),
    ("2026-11-24", "Guru Nanak Jayanti", "holiday", 2),
]


def main() -> None:
    rows = []
    for d, name in sorted(holidays.India(years=[2026], subdiv="TG", language="en_IN").items()):
        ts = pd.Timestamp(d)
        if START <= ts <= END:
            rows.append({"date": ts.date().isoformat(), "name": name, "type": "holiday", "impact_level": 3})
    for date, name, typ, impact in CURATED:
        rows.append({"date": date, "name": name, "type": typ, "impact_level": impact})

    df = pd.DataFrame(rows).drop_duplicates(subset=["date", "name"]).sort_values("date")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} events ({df.type.value_counts().to_dict()}) -> {OUT}")


if __name__ == "__main__":
    main()
