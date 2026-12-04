"""Shared pytest setup: make backend/ and ml/ importable, and expose the app."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def sample_route_stop(client):
    """A real (route, stop) pair that exists in the warehouse."""
    detail = client.get("/api/routes/219").json()
    stops = [s for s in detail["stops"] if s["direction"] == 0]
    mid = stops[len(stops) // 2]
    return "219", mid["stop_id"]
