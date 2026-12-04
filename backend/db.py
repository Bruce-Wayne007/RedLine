"""SQLite access helpers for the FastAPI layer.

One connection per request (cheap for SQLite with WAL) keeps things thread-safe
under uvicorn's default thread pool without a connection pool dependency.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("REDLINE_DB", ROOT / "data" / "redline.db"))


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = OFF")
    return conn


def rows_to_dicts(rows) -> list[dict]:
    return [dict(r) for r in rows]
