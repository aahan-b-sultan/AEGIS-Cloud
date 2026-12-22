"""Scan history model."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Index, Integer, String, Text

from app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ScanLog(Base):
    __tablename__ = "scan_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=_utcnow, nullable=False, index=True)
    filename = Column(String(255), nullable=True)
    recording_id = Column(String(120), nullable=True)
    frame_index = Column(Integer, nullable=True)

    target_class = Column(String(32), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    is_threat = Column(Boolean, default=False, nullable=False)
    is_uncertain = Column(Boolean, default=False, nullable=False)
    probabilities = Column(Text, nullable=True)

    heatmap_json = Column(Text, nullable=True)
    telemetry_json = Column(Text, nullable=True)
    model_version = Column(String(80), nullable=True)
    latency_ms = Column(Float, nullable=True)

    true_label = Column(String(32), nullable=True)
    is_correct = Column(Boolean, nullable=True)
    user_verified = Column(Boolean, default=False, nullable=False)
    corrected_label = Column(String(32), nullable=True)
    session_id = Column(String(160), nullable=True, index=True)

    __table_args__ = (
        Index("ix_scan_logs_timestamp_class", "timestamp", "target_class"),
    )
