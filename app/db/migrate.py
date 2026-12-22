"""Lightweight SQLite schema migration for the copied project."""

from __future__ import annotations

import logging

from sqlalchemy import inspect, text

from app.db.session import Base, engine
from app.models import ScanLog, User  # noqa: F401  (register metadata)

logger = logging.getLogger(__name__)

_SCAN_COLUMNS: dict[str, str] = {
    "timestamp": "DATETIME",
    "filename": "VARCHAR(255)",
    "recording_id": "VARCHAR(120)",
    "frame_index": "INTEGER",
    "target_class": "VARCHAR(32)",
    "confidence": "FLOAT",
    "is_threat": "BOOLEAN",
    "is_uncertain": "BOOLEAN",
    "probabilities": "TEXT",
    "heatmap_json": "TEXT",
    "telemetry_json": "TEXT",
    "model_version": "VARCHAR(80)",
    "latency_ms": "FLOAT",
    "true_label": "VARCHAR(32)",
    "is_correct": "BOOLEAN",
    "user_verified": "BOOLEAN",
    "corrected_label": "VARCHAR(32)",
    "session_id": "VARCHAR(160)",
}

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_scan_logs_timestamp ON scan_logs(timestamp)",
    "CREATE INDEX IF NOT EXISTS ix_scan_logs_target_class ON scan_logs(target_class)",
    "CREATE INDEX IF NOT EXISTS ix_scan_logs_session_id ON scan_logs(session_id)",
    "CREATE INDEX IF NOT EXISTS ix_scan_logs_timestamp_class "
    "ON scan_logs(timestamp, target_class)",
)


def ensure_schema() -> list[str]:
    Base.metadata.create_all(bind=engine)
    added: list[str] = []
    inspector = inspect(engine)
    if "scan_logs" not in inspector.get_table_names():
        return added

    existing = {column["name"] for column in inspector.get_columns("scan_logs")}
    with engine.begin() as connection:
        for name, ddl in _SCAN_COLUMNS.items():
            if name not in existing:
                connection.execute(
                    text(f"ALTER TABLE scan_logs ADD COLUMN {name} {ddl}")
                )
                added.append(name)
        for statement in _INDEXES:
            connection.execute(text(statement))
    if added:
        logger.info("Added scan_logs columns: %s", ", ".join(added))
    return added
