"""API contract tests (FastAPI TestClient against the real warehouse)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models"]["delay"] and body["models"]["crowd"]
    assert body["db_rows"] > 1_000_000


def test_list_routes(client):
    r = client.get("/api/routes")
    assert r.status_code == 200
    routes = r.json()
    assert len(routes) == 14
    assert {"route_id", "name", "type", "avg_delay"} <= set(routes[0])


def test_stop_search(client):
    r = client.get("/api/stops", params={"q": "koti", "limit": 5})
    assert r.status_code == 200
    assert any("koti" in s["name"].lower() for s in r.json())


def test_route_detail_has_shape_and_stops(client):
    r = client.get("/api/routes/300")
    assert r.status_code == 200
    body = r.json()
    assert len(body["stops"]) > 20
    assert len(body["shape"]) > 10


def test_unknown_route_404(client):
    assert client.get("/api/routes/9999").status_code == 404


def test_predict_contract(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/predict", params={"route_id": route, "stop_id": stop, "time": "18:30"})
    assert r.status_code == 200
    p = r.json()
    assert -3 <= p["predicted_low"] <= p["predicted_delay"] <= p["predicted_high"] <= 120
    assert p["predicted_crowd"] in ("Empty", "Moderate", "Packed")
    assert 0 <= p["confidence"] <= 1
    assert len(p["reasons"]) == 3
    assert len(p["alternatives"]) == 4
    assert p["model_version"].startswith("delay-")


def test_predict_reasons_are_plain_english(client, sample_route_stop):
    route, stop = sample_route_stop
    p = client.get("/api/predict", params={"route_id": route, "stop_id": stop}).json()
    for reason in p["reasons"]:
        assert reason["reason"] and reason["impact"]


def test_predict_rejects_stop_not_on_route(client):
    r = client.get("/api/predict", params={"route_id": "219", "stop_id": "does-not-exist"})
    assert r.status_code == 404
    body = r.json()
    text = (body.get("message") or body.get("detail") or "").lower()
    assert "not served" in text or "not on" in text


def test_predict_rejects_bad_time(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/predict", params={"route_id": route, "stop_id": stop, "time": "25 o'clock"})
    assert r.status_code == 422


def test_predict_rejects_far_future(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/predict", params={"route_id": route, "stop_id": stop, "time": "2027-06-01 08:00"})
    assert r.status_code == 422


def test_best_time_window(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/best-time", params={"route_id": route, "stop_id": stop,
                                             "start": "08:00", "end": "10:00", "step_min": 15})
    assert r.status_code == 200
    b = r.json()
    assert len(b["candidates"]) == 9
    assert b["best_time"] in [c["time"] for c in b["candidates"]]
    assert b["predicted_crowd"] in ("Empty", "Moderate", "Packed")


def test_best_time_rejects_inverted_window(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/best-time", params={"route_id": route, "stop_id": stop,
                                             "start": "10:00", "end": "08:00"})
    assert r.status_code == 422


def test_report_roundtrip(client):
    payload = {"route_id": "300", "reported_delay": 9, "reported_crowd": "Moderate",
               "user_note": "pytest - rain at Koti"}
    r = client.post("/api/report", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["report_id"] > 0
    assert body["total_reports"] >= 1

    recent = client.get("/api/reports/recent").json()
    assert any(x["user_note"] == payload["user_note"] for x in recent)

    # clean up so repeated runs stay idempotent
    conn = sqlite3.connect(ROOT / "data" / "redline.db")
    conn.execute("DELETE FROM commuter_reports WHERE report_id = ?", (body["report_id"],))
    conn.commit()
    conn.close()


def test_report_validation(client):
    assert client.post("/api/report", json={"route_id": "300", "reported_delay": 500,
                                            "reported_crowd": "Packed"}).status_code == 422
    assert client.post("/api/report", json={"route_id": "300", "reported_delay": 5,
                                            "reported_crowd": "Full"}).status_code == 422
    assert client.post("/api/report", json={"route_id": "nope", "reported_delay": 5,
                                            "reported_crowd": "Packed"}).status_code == 404


def test_history(client, sample_route_stop):
    route, stop = sample_route_stop
    r = client.get("/api/history", params={"route_id": route, "stop_id": stop, "days": 7})
    assert r.status_code == 200
    h = r.json()
    assert h["summary"]["n"] > 0
    assert len(h["by_hour"]) >= 10


def test_insights(client):
    r = client.get("/api/insights")
    assert r.status_code == 200
    d = r.json()
    assert len(d["by_hour"]) == 24
    assert len(d["routes"]) == 14
    assert len(d["heatmap"]) == 7 * 24
    assert 0 <= d["kpi"]["on_time_pct"] <= 100


def test_status_snapshot(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    s = r.json()
    assert len(s["delayed"]) == 3 and len(s["crowded"]) == 3


def test_about(client):
    a = client.get("/api/about").json()
    assert a["models"], "model registry should have rows"
    assert a["data"]["provenance"]["delay_and_crowd"].startswith("simulated")
