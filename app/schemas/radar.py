"""Pydantic response models for the AEGIS API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ClassLabel = Literal["car", "truck", "cyclist", "human", "drone", "bird"]


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    username: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    is_active: bool
    is_superuser: bool


class Telemetry(BaseModel):
    range_bin: int
    doppler_bin: int
    range_m: float
    radial_velocity_kmh: float
    peak_power_dbm: float
    noise_floor_dbm: float
    snr_proxy_db: float
    doppler_spread_kmh: float
    range_extent_m: float
    total_power_dbm: float
    active_range_bins: int


class ScenarioResponse(BaseModel):
    status: str = "ready"
    scenario_class: str | None = None
    recording_id: str | None = None
    session_group: str | None = None
    frame_count: int = 0
    source: str = "dataset"
    filename: str | None = None
    message: str
    eval_mode: bool = False
    loop: bool = True
    nominal_frame_interval_ms: int = 400
    range_offset_m: float = 0.0
    segment_count: int = 0


class ScanResponse(BaseModel):
    status: str = "ok"
    scan_id: int | None = None
    frame_index: int
    total_frames: int
    recording_id: str | None = None
    source: str
    filename: str | None = None
    target_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_threat: bool
    is_uncertain: bool
    probabilities: dict[str, float]
    entropy: float
    telemetry: Telemetry
    heatmap_data: list[list[float]]
    ground_truth: str | None = None
    is_correct: bool | None = None
    eval_mode: bool = False
    model_version: str
    latency_ms: float
    inference_ms: float
    frame_interval_ms: int = 400
    range_offset_m: float = 0.0
    timestamp: datetime


class FeedbackRequest(BaseModel):
    scan_id: int
    corrected_label: ClassLabel


class FeedbackResponse(BaseModel):
    scan_id: int
    corrected_label: str
    is_threat: bool
    message: str


class HistoryItem(BaseModel):
    id: int
    timestamp: datetime
    filename: str | None = None
    recording_id: str | None = None
    frame_index: int | None = None
    target_class: str
    confidence: float
    is_threat: bool
    is_uncertain: bool
    probabilities: dict[str, float] | None = None
    telemetry: dict | None = None
    model_version: str | None = None
    latency_ms: float | None = None
    true_label: str | None = None
    is_correct: bool | None = None
    user_verified: bool
    corrected_label: str | None = None


class StatsResponse(BaseModel):
    total_scans: int
    threats: int
    uncertain: int
    verified: int
    avg_confidence: float
    evaluated: int
    correct: int
    accuracy: float | None
    effective_counts: dict[str, int]
    predicted_counts: dict[str, int]
    by_class: dict[str, dict]
    timeline: list[dict]


class EvalModeRequest(BaseModel):
    enabled: bool


class SessionResponse(BaseModel):
    status: str
    active: bool
    source: str | None = None
    scenario_class: str | None = None
    recording_id: str | None = None
    frame_count: int = 0
    cursor: int = 0
    range_offset_m: float = 0.0
    eval_mode: bool = False
    segment_count: int = 0
    complete: bool = False
    loop: bool = True
    filename: str | None = None


class HealthResponse(BaseModel):
    status: str
    environment: str
    model_loaded: bool
    model_version: str | None = None
    provider: str | None = None
    dataset_recordings: int
    dataset_frames: int
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    loaded: bool
    model_version: str | None = None
    provider: str | None = None
    metadata: dict
    error: str | None = None
