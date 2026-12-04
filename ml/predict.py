"""
Stage 3.3 - Serving-side inference: delay + interval + crowd + "Why?" reasons.

    predictor = Predictor()
    predictor.predict("219", "<stop_id>", pd.Timestamp("2026-12-04 18:15"))

Returns a plain dict, ready for FastAPI to serialise. The SHAP explanation is
cached per feature row so repeated requests for the same context are cheap.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import threading
import numpy as np
import pandas as pd

from features import (CROWD_CLASSES, DB, FEATURES, REASON_TEXT, connect, features_for,
                      live_features, route_attributes, route_code_map)

ART = Path(__file__).resolve().parent / "artifacts"

CROWD_PENALTY = {"Empty": 0.0, "Moderate": 5.0, "Packed": 15.0}


class Predictor:
    """Loads the registered artifacts once and serves predictions."""

    def __init__(self, db_path: Path | str = DB):
        self.meta = json.loads((ART / "meta.json").read_text())
        self.delay_model = joblib.load(ART / "delay_model.joblib")
        self.crowd_model = joblib.load(ART / "crowd_model.joblib")
        self.q10 = joblib.load(ART / "delay_q10.joblib")
        self.q90 = joblib.load(ART / "delay_q90.joblib")
        self.db_path = db_path
        # One long-lived read connection, shared across uvicorn worker threads:
        # check_same_thread=False + a lock keeps it safe and fast (WAL reads).
        self._conn = sqlite3.connect(str(db_path), timeout=30, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._code_map = route_code_map(self._conn)
        self._attrs = route_attributes(self._conn)
        self._explainer = None
        self._crowd_explainer = None
        self.version = self.meta["versions"]
        self.features = self.meta.get("features") or features_for(self._code_map)
        # ---- preload static context once (route_stops, stops, route means) ----
        self._rs_meta = {
            (r, s_): (int(d), int(o), int(off)) for r, s_, d, o, off in self._conn.execute(
                "SELECT route_id, stop_id, direction, stop_order, scheduled_offset_min FROM route_stops")
        }
        self._stop_meta = {
            s_: (int(nc), int(no)) for s_, nc, no in self._conn.execute(
                "SELECT stop_id, near_colleges, near_offices FROM stops")
        }
        self._route_mean = {
            r: float(v) for r, v in self._conn.execute(
                "SELECT route_id, AVG(delay_min) FROM trip_logs GROUP BY route_id")
        }

    # -- helpers ---------------------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def _features(self, route_id, stop_id, target, **ctx) -> pd.DataFrame:
        with self._lock:
            return live_features(self._conn, route_id, stop_id, target,
                             code_map=self._code_map, attrs=self._attrs,
                             features=self.features, rs_meta=self._rs_meta,
                             stop_meta=self._stop_meta,
                             route_mean=self._route_mean.get(route_id), **ctx)

    def _explain(self, X: pd.DataFrame, crowd: bool = False) -> list[tuple[str, float]]:
        """SHAP contribution per feature for one row, largest absolute first."""
        import shap
        if crowd:
            if self._crowd_explainer is None:
                self._crowd_explainer = shap.TreeExplainer(self.crowd_model)
            sv = self._crowd_explainer.shap_values(X)
            pred_idx = int(self.crowd_model.predict(X)[0])
            # normalise across shap versions: list[class] or 3-D array
            if isinstance(sv, list):
                arr = np.asarray(sv[pred_idx])[0]
            else:
                arr = np.asarray(sv)
                arr = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]
        else:
            if self._explainer is None:
                self._explainer = shap.TreeExplainer(self.delay_model)
            arr = np.asarray(self._explainer.shap_values(X))
            arr = arr[0] if arr.ndim > 1 else arr
        pairs = list(zip(self.features, arr))
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        return pairs

    @staticmethod
    def _reasons(pairs: list[tuple[str, float]], target_name: str, n: int = 3) -> list[dict]:
        reasons = []
        for feat, val in pairs:
            if abs(val) < 0.05 or len(reasons) >= n:
                break
            if feat.startswith("route_"):
                text = f"Route {feat[6:]} is usually one of the slower ones"
            else:
                text = REASON_TEXT.get(feat, feat.replace("_", " "))
            if target_name == "delay":
                impact = "adds about %.0f min" % val if val > 0 else "saves about %.0f min" % -val
            else:
                impact = "pushes crowding up" if val > 0 else "keeps crowding down"
            reasons.append({"feature": feat, "reason": text, "impact": impact,
                            "direction": "up" if val > 0 else "down", "value": round(float(val), 2)})
        return reasons

    # -- main API --------------------------------------------------------
    def predict(self, route_id: str, stop_id: str, target: pd.Timestamp, rainfall_mm: float = 0.0,
                temperature_c: float | None = None, is_holiday: int = 0, event_impact: int = 0,
                festival_impact: int = 0, exam_impact: int = 0, explain: bool = True) -> dict:
        X = self._features(route_id, stop_id, target, rainfall_mm=rainfall_mm,
                           temperature_c=temperature_c, is_holiday=is_holiday,
                           event_impact=event_impact, festival_impact=festival_impact,
                           exam_impact=exam_impact)
        delay = float(self.delay_model.predict(X)[0])
        lo = float(self.q10.predict(X)[0])
        hi = float(self.q90.predict(X)[0])
        lo, hi = min(lo, delay), max(hi, delay)

        proba = self.crowd_model.predict_proba(X)[0]
        # models may be trained on integer codes (0/1/2) or on the label strings
        classes = [c if isinstance(c, str) else CROWD_CLASSES[int(c)]
                   for c in self.crowd_model.classes_]
        crowd = classes[int(np.argmax(proba))]
        crowd_conf = float(np.max(proba))

        width = hi - lo
        confidence = float(np.clip(0.92 - 0.012 * width, 0.35, 0.92))

        reasons = self._reasons(self._explain(X), "delay") if explain else []
        crowd_reasons = self._reasons(self._explain(X, crowd=True), "crowd") if explain else []

        return {
            "route_id": route_id, "stop_id": stop_id,
            "target_time": target.strftime("%Y-%m-%d %H:%M"),
            "predicted_delay": round(delay, 1),
            "predicted_low": round(lo, 1),
            "predicted_high": round(hi, 1),
            "delay_status": "on_time" if delay <= 2 else ("minor" if delay <= 7 else "major"),
            "predicted_crowd": crowd,
            "crowd_confidence": round(crowd_conf, 2),
            "crowd_proba": {c: round(float(p), 3) for c, p in zip(classes, proba)},
            "confidence": round(confidence, 2),
            "reasons": reasons,
            "crowd_reasons": crowd_reasons,
            "model_version": self.version["delay"],
        }

    # -- "best time to leave" -------------------------------------------
    def best_time(self, route_id: str, stop_id: str, start: pd.Timestamp, end: pd.Timestamp,
                  step_min: int = 10, rainfall_mm: float = 0.0, is_holiday: int = 0) -> dict:
        """Score every candidate departure in the window: lower delay + crowd = better."""
        candidates = []
        t = start
        while t <= end:
            p = self.predict(route_id, stop_id, t, rainfall_mm=rainfall_mm, is_holiday=is_holiday,
                             explain=False)
            score = p["predicted_delay"] + CROWD_PENALTY[p["predicted_crowd"]]
            candidates.append({
                "time": t.strftime("%H:%M"),
                "predicted_delay": p["predicted_delay"],
                "predicted_crowd": p["predicted_crowd"],
                "score": round(score, 1),
            })
            t += pd.Timedelta(minutes=step_min)
        if not candidates:
            raise ValueError("empty time window")
        best = min(candidates, key=lambda c: c["score"])
        typical = float(np.median([c["score"] for c in candidates]))
        improvement = round((1 - best["score"] / typical) * 100) if typical > 0 else 0

        # compare with the crowd a typical departure in the window faces
        packed_now = sum(1 for c in candidates if c["predicted_crowd"] == "Packed")
        return {
            "best_time": best["time"],
            "predicted_delay": best["predicted_delay"],
            "predicted_crowd": best["predicted_crowd"],
            "improvement_pct": improvement,
            "window": [start.strftime("%H:%M"), end.strftime("%H:%M")],
            "candidates": candidates,
            "packed_slots": packed_now,
        }


# convenience singleton for the API layer
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor
