"""Catalog endpoints: /routes and /stops."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from db import get_conn
from schemas import RouteOut, StopOut
from services import shapes

router = APIRouter(tags=["catalog"])


@router.get("/routes", response_model=list[RouteOut], summary="All covered routes with live stats")
def list_routes():
    conn = get_conn()
    rows = conn.execute("""
        SELECT r.route_id, r.route_number, r.name, r.start_stop, r.end_stop, r.type,
               s.avg_delay, s.packed_pct
        FROM routes r LEFT JOIN v_route_stats s USING (route_id)
        ORDER BY r.route_number
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@router.get("/routes/{route_id}", summary="Route detail: stops, timetable offsets and map line")
def route_detail(route_id: str):
    conn = get_conn()
    route = conn.execute("SELECT * FROM routes WHERE route_id = ?", (route_id,)).fetchone()
    if not route:
        conn.close()
        raise HTTPException(404, f"Route '{route_id}' is not covered by RedLine")
    stops = conn.execute("""
        SELECT rs.direction, rs.stop_order, rs.scheduled_offset_min, s.stop_id, s.name,
               s.latitude, s.longitude, s.area, s.near_colleges, s.near_offices
        FROM route_stops rs JOIN stops s USING (stop_id)
        WHERE rs.route_id = ? ORDER BY rs.direction, rs.stop_order
    """, (route_id,)).fetchall()
    stats = conn.execute("SELECT * FROM v_route_stats WHERE route_id = ?", (route_id,)).fetchone()
    sched = conn.execute("""SELECT direction_id, departure_time FROM schedules
                            WHERE route_id = ? ORDER BY depart_min LIMIT 400""", (route_id,)).fetchall()
    conn.close()
    return {
        "route": dict(route),
        "stats": dict(stats) if stats else None,
        "stops": [dict(s) for s in stops],
        "departures": [dict(s) for s in sched],
        "shape": shapes().get(route_id, []),
    }


@router.get("/stops", response_model=list[StopOut], summary="Search stops by name (typeahead)")
def search_stops(q: str = Query("", max_length=60), limit: int = Query(12, ge=1, le=50),
                 route_id: str | None = None):
    conn = get_conn()
    if route_id:
        rows = conn.execute("""
            SELECT s.stop_id, s.name, s.latitude, s.longitude, s.area
            FROM route_stops rs JOIN stops s USING (stop_id)
            WHERE rs.route_id = ? AND s.name LIKE ?
            GROUP BY s.stop_id ORDER BY rs.stop_order LIMIT ?
        """, (route_id, f"%{q}%", limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT stop_id, name, latitude, longitude, area FROM stops
            WHERE name LIKE ? ORDER BY name LIMIT ?
        """, (f"%{q}%", limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@router.get("/stops/{stop_id}", summary="Stop detail with every route that serves it")
def stop_detail(stop_id: str):
    conn = get_conn()
    stop = conn.execute("SELECT * FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
    if not stop:
        conn.close()
        raise HTTPException(404, "Unknown stop")
    routes = conn.execute("""
        SELECT r.route_id, r.route_number, r.name, rs.stop_order, rs.direction
        FROM route_stops rs JOIN routes r USING (route_id)
        WHERE rs.stop_id = ? ORDER BY r.route_number
    """, (stop_id,)).fetchall()
    conn.close()
    return {"stop": dict(stop), "routes": [dict(r) for r in routes]}
