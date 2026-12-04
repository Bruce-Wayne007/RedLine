"""Pydantic models: validation + the shapes the frontend consumes."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class RouteOut(BaseModel):
    route_id: str
    route_number: str
    name: str
    start_stop: str
    end_stop: str
    type: str
    avg_delay: float | None = None
    packed_pct: float | None = None


class StopOut(BaseModel):
    stop_id: str
    name: str
    latitude: float
    longitude: float
    area: str | None = None


class Reason(BaseModel):
    feature: str
    reason: str
    impact: str
    direction: Literal["up", "down"]
    value: float


class PredictionOut(BaseModel):
    route_id: str
    stop_id: str
    target_time: str
    predicted_delay: float
    predicted_low: float
    predicted_high: float
    delay_status: Literal["on_time", "minor", "major"]
    predicted_crowd: Literal["Empty", "Moderate", "Packed"]
    crowd_confidence: float
    crowd_proba: dict[str, float]
    confidence: float
    reasons: list[Reason]
    crowd_reasons: list[Reason]
    model_version: str
    # enrichment added by the API layer
    route_name: str | None = None
    stop_name: str | None = None
    weather: dict | None = None
    alternatives: list[dict] = []


class ReportIn(BaseModel):
    route_id: str = Field(..., min_length=1, max_length=20)
    stop_id: str | None = Field(None, max_length=20)
    reported_delay: int = Field(..., ge=0, le=180, description="minutes late (0 = on time)")
    reported_crowd: Literal["Empty", "Moderate", "Packed"]
    user_note: str | None = Field(None, max_length=240)
    timestamp: datetime | None = Field(None, description="when you saw the bus; defaults to now")

    @field_validator("user_note")
    @classmethod
    def clean_note(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = " ".join(v.split()).strip()
        return v or None


class ReportOut(BaseModel):
    report_id: int
    message: str
    total_reports: int


class BestTimeOut(BaseModel):
    best_time: str
    predicted_delay: float
    predicted_crowd: str
    improvement_pct: int
    window: list[str]
    candidates: list[dict]
    packed_slots: int


class HealthOut(BaseModel):
    status: str
    models: dict
    db_rows: int
