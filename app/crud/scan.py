"""Database operations for scan history and analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.models.scan import ScanLog
from app.services.radar_data import CLASSES


def create_scan_log(db: Session, **values: Any) -> ScanLog:
    scan = ScanLog(**values)
    db.add(scan)
    db.commit()
    db.refresh(scan)
    return scan


def get_scan(db: Session, scan_id: int) -> ScanLog | None:
    return db.get(ScanLog, scan_id)


def get_recent_scans(
    db: Session, *, limit: int = 50, offset: int = 0
) -> list[ScanLog]:
    return (
        db.query(ScanLog)
        .order_by(ScanLog.timestamp.desc(), ScanLog.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def update_feedback(
    db: Session, scan: ScanLog, corrected_label: str
) -> ScanLog:
    scan.corrected_label = corrected_label
    scan.user_verified = True
    scan.is_threat = corrected_label == "drone"
    if scan.true_label:
        scan.is_correct = corrected_label == scan.true_label
    db.commit()
    db.refresh(scan)
    return scan


def get_stats(db: Session) -> dict:
    total = int(db.query(func.count(ScanLog.id)).scalar() or 0)
    threats = int(
        db.query(func.count(ScanLog.id))
        .filter(ScanLog.is_threat.is_(True))
        .scalar()
        or 0
    )
    uncertain = int(
        db.query(func.count(ScanLog.id))
        .filter(ScanLog.is_uncertain.is_(True))
        .scalar()
        or 0
    )
    verified = int(
        db.query(func.count(ScanLog.id))
        .filter(ScanLog.user_verified.is_(True))
        .scalar()
        or 0
    )
    avg_confidence = float(
        db.query(func.avg(ScanLog.confidence)).scalar() or 0.0
    )
    evaluated = int(
        db.query(func.count(ScanLog.id))
        .filter(ScanLog.is_correct.isnot(None))
        .scalar()
        or 0
    )
    correct = int(
        db.query(func.count(ScanLog.id))
        .filter(ScanLog.is_correct.is_(True))
        .scalar()
        or 0
    )
    accuracy = (correct / evaluated) if evaluated else None

    effective_label = case(
        (ScanLog.user_verified.is_(True), ScanLog.corrected_label),
        else_=ScanLog.target_class,
    )
    effective_rows = (
        db.query(effective_label.label("label"), func.count(ScanLog.id))
        .group_by(effective_label)
        .all()
    )
    predicted_rows = (
        db.query(ScanLog.target_class, func.count(ScanLog.id))
        .group_by(ScanLog.target_class)
        .all()
    )
    effective_counts = {
        str(label): int(count) for label, count in effective_rows if label is not None
    }
    predicted_counts = {
        str(label): int(count) for label, count in predicted_rows if label is not None
    }

    by_class: dict[str, dict] = {}
    for class_name in CLASSES:
        count = int(
            db.query(func.count(ScanLog.id))
            .filter(effective_label == class_name)
            .scalar()
            or 0
        )
        class_confidence = float(
            db.query(func.avg(ScanLog.confidence))
            .filter(effective_label == class_name)
            .scalar()
            or 0.0
        )
        class_threats = int(
            db.query(func.count(ScanLog.id))
            .filter(effective_label == class_name, ScanLog.is_threat.is_(True))
            .scalar()
            or 0
        )
        class_verified = int(
            db.query(func.count(ScanLog.id))
            .filter(effective_label == class_name, ScanLog.user_verified.is_(True))
            .scalar()
            or 0
        )
        by_class[class_name] = {
            "count": count,
            "avg_confidence": class_confidence,
            "threats": class_threats,
            "verified": class_verified,
        }

    hour_expr = func.strftime("%Y-%m-%d %H:00", ScanLog.timestamp)
    timeline_rows = (
        db.query(hour_expr.label("hour"), func.count(ScanLog.id))
        .group_by(hour_expr)
        .order_by(hour_expr.desc())
        .limit(24)
        .all()
    )
    timeline = [
        {"hour": str(hour), "count": int(count)}
        for hour, count in reversed(timeline_rows)
    ]

    return {
        "total_scans": total,
        "threats": threats,
        "uncertain": uncertain,
        "verified": verified,
        "avg_confidence": avg_confidence,
        "evaluated": evaluated,
        "correct": correct,
        "accuracy": accuracy,
        "effective_counts": effective_counts,
        "predicted_counts": predicted_counts,
        "by_class": by_class,
        "timeline": timeline,
    }
