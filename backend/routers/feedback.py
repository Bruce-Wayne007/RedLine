"""/report (commuter feedback) and /history (recent observations)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from db import get_conn
from schemas import ReportIn, ReportOut

router = APIRouter(tags=["feedback"])


@router.post("/report", response_model=ReportOut, summary="Submit a 10-second commuter report")
def submit_report(body: ReportIn):
    conn = get_conn()
    if not conn.execute("SELECT 1 FROM routes WHERE route_id = ?", (body.route_id,)).fetchone():
        conn.close()
        raise HTTPException(404, f"Route '{body.route_id}' is not covered by RedLine")
    if body.stop_id and not conn.execute("SELECT 1 FROM stops WHERE stop_id = ?",
                                         (body.stop_id,)).fetchone():
        conn.close()
        raise HTTPException(404, "Unknown stop")

    ts = (body.timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M")
    cur = conn.execute("""INSERT INTO commuter_reports
        (route_id, stop_id, timestamp, reported_delay, reported_crowd, user_note)
        VALUES (?,?,?,?,?,?)""",
        (body.route_id, body.stop_id, ts, body.reported_delay, body.reported_crowd, body.user_note))
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM commuter_reports").fetchone()[0]
    conn.close()
    return {"report_id": cur.lastrowid,
            "message": "Thanks! Your report joins the next weekly retraining run.",
            "total_reports": total}


@router.get("/reports/count", summary="How many commuter reports have been collected")
def reports_count():
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) FROM commuter_reports").fetchone()[0]
    used = conn.execute("SELECT COUNT(*) FROM commuter_reports WHERE used_in_training = 1").fetchone()[0]
    conn.close()
    return {"total": total, "used_in_training": used}


@router.get("/reports/recent", summary="Latest reports (shown on the report page)")
def recent_reports(limit: int = Query(10, ge=1, le=50)):
    conn = get_conn()
    rows = conn.execute("""
        SELECT c.report_id, c.route_id, r.name AS route_name, s.name AS stop_name,
               c.timestamp, c.reported_delay, c.reported_crowd, c.user_note
        FROM commuter_reports c
        JOIN routes r USING (route_id)
        LEFT JOIN stops s USING (stop_id)
        ORDER BY c.report_id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@router.get("/history", summary="Recent delay/crowd history for a route + stop")
def history(route_id: str = Query(...), stop_id: str = Query(...),
            days: int = Query(14, ge=1, le=60)):
    conn = get_conn()
    row = conn.execute("""SELECT 1 FROM route_stops WHERE route_id = ? AND stop_id = ? LIMIT 1""",
                       (route_id, stop_id)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "This stop is not on that route")

    since = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    df = pd.read_sql_query("""
        SELECT scheduled_time, delay_min, crowd_level, crowd_score, hour, date
        FROM trip_logs WHERE route_id = ? AND stop_id = ? AND date >= ?
        ORDER BY scheduled_time
    """, conn, params=(route_id, stop_id, since))
    route_name = conn.execute("SELECT name FROM routes WHERE route_id = ?", (route_id,)).fetchone()
    stop_name = conn.execute("SELECT name FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
    conn.close()

    if df.empty:
        return {"route_id": route_id, "stop_id": stop_id, "series": [], "by_hour": [], "summary": {}}

    by_hour = (df.groupby("hour")
                 .agg(avg_delay=("delay_min", "mean"), avg_crowd=("crowd_score", "mean"), n=("delay_min", "size"))
                 .reset_index().round(1).to_dict("records"))
    series = [{"t": r.scheduled_time, "delay": r.delay_min, "crowd": r.crowd_level}
              for r in df.tail(400).itertuples()]
    return {
        "route_id": route_id, "stop_id": stop_id,
        "route_name": route_name[0] if route_name else route_id,
        "stop_name": stop_name[0] if stop_name else stop_id,
        "series": series, "by_hour": by_hour,
        "summary": {"n": int(len(df)), "avg_delay": round(float(df.delay_min.mean()), 1),
                    "median_delay": float(df.delay_min.median()),
                    "p90_delay": float(df.delay_min.quantile(0.9)),
                    "packed_pct": round(float((df.crowd_level == "Packed").mean() * 100), 1)},
    }
