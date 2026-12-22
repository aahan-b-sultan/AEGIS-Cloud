"""Range-Doppler session, scan, history, feedback, and report endpoints."""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime, timezone
from typing import Annotated

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.core.security import get_current_user, get_session_key
from app.crud.scan import (
    create_scan_log,
    get_recent_scans,
    get_scan,
    get_stats,
    update_feedback,
)
from app.db.session import get_db
from app.models.scan import ScanLog
from app.models.user import User
from app.schemas.radar import (
    EvalModeRequest,
    FeedbackRequest,
    FeedbackResponse,
    HistoryItem,
    ModelInfoResponse,
    ScanResponse,
    ScenarioResponse,
    SessionResponse,
    StatsResponse,
)
from app.services.catalog import catalog_summary, get_recordings
from app.services.inference import get_engine
from app.services.mixed_flow import DEFAULT_TARGET_FRAMES
from app.services.playback import session_store
from app.services.radar_data import (
    CLASSES,
    NOMINAL_FRAME_INTERVAL_MS,
    parse_uploaded_csv,
    select_recording,
    telemetry,
)
from app.services.report_generator import generate_pdf_report

logger = logging.getLogger(__name__)
router = APIRouter(tags=["radar"])
settings = get_settings()


def _scenario_response(
    *,
    session,
    scenario_class: str | None,
    message: str,
) -> ScenarioResponse:
    return ScenarioResponse(
        status="ready",
        scenario_class=scenario_class,
        recording_id=session.recording_id,
        session_group=session.session_group,
        frame_count=session.total_frames,
        source=session.source,
        filename=session.filename,
        message=message,
        eval_mode=session.eval_mode,
        loop=session.loop,
        nominal_frame_interval_ms=NOMINAL_FRAME_INTERVAL_MS,
        range_offset_m=session.range_offset(session.cursor),
        segment_count=session.segment_count,
    )


def _session_response(key: str) -> SessionResponse:
    snapshot = session_store.snapshot(key)
    return SessionResponse(
        status=snapshot.get("status", "idle"),
        active=bool(snapshot.get("active")),
        source=snapshot.get("source"),
        scenario_class=snapshot.get("scenario_class"),
        recording_id=snapshot.get("recording_id"),
        frame_count=int(snapshot.get("frame_count", 0)),
        cursor=int(snapshot.get("cursor", 0)),
        range_offset_m=float(snapshot.get("range_offset_m", 0.0)),
        eval_mode=bool(snapshot.get("eval_mode", False)),
        segment_count=int(snapshot.get("segment_count", 0)),
        complete=bool(snapshot.get("complete", False)),
        loop=bool(snapshot.get("loop", True)),
        filename=snapshot.get("filename"),
    )


def _history_item(scan: ScanLog) -> HistoryItem:
    probabilities = None
    if scan.probabilities:
        try:
            probabilities = {
                str(k): float(v) for k, v in json.loads(scan.probabilities).items()
            }
        except (ValueError, TypeError):
            probabilities = None
    telemetry_data = None
    if scan.telemetry_json:
        try:
            telemetry_data = json.loads(scan.telemetry_json)
        except (ValueError, TypeError):
            telemetry_data = None
    return HistoryItem(
        id=scan.id,
        timestamp=scan.timestamp,
        filename=scan.filename,
        recording_id=scan.recording_id,
        frame_index=scan.frame_index,
        target_class=scan.target_class,
        confidence=float(scan.confidence or 0.0),
        is_threat=bool(scan.is_threat),
        is_uncertain=bool(scan.is_uncertain),
        probabilities=probabilities,
        telemetry=telemetry_data,
        model_version=scan.model_version,
        latency_ms=scan.latency_ms,
        true_label=scan.true_label,
        is_correct=scan.is_correct,
        user_verified=bool(scan.user_verified),
        corrected_label=scan.corrected_label,
    )


@router.post("/load-scenario/{category}", response_model=ScenarioResponse)
def load_scenario(
    category: str,
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> ScenarioResponse:
    category = category.lower()
    if category not in CLASSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Category must be one of {', '.join(CLASSES)}",
        )
    recordings = get_recordings()
    if not recordings:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset is unavailable on this server",
        )
    try:
        recording = select_recording(recordings, category=category, rng=random)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    current = session_store.get(session_key)
    session = session_store.load_recording(
        session_key,
        recording,
        loop=True,
        eval_mode=bool(current.eval_mode) if current else False,
    )
    return _scenario_response(
        session=session,
        scenario_class=recording.class_name,
        message=f"Loaded {recording.class_name} recording {recording.recording_id}",
    )


@router.post("/load-random", response_model=ScenarioResponse)
def load_random(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
    reveal: bool = Query(default=False),
    category: str | None = Query(default=None),
) -> ScenarioResponse:
    recordings = get_recordings()
    if not recordings:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset is unavailable on this server",
        )
    if category is not None and category.lower() not in CLASSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Category must be one of {', '.join(CLASSES)}",
        )
    try:
        recording = select_recording(
            recordings,
            category=category.lower() if category else None,
            rng=random,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    current = session_store.get(session_key)
    eval_mode = bool(current.eval_mode) if current else False
    session = session_store.load_recording(
        session_key,
        recording,
        loop=True,
        eval_mode=eval_mode,
        blind=not (reveal or eval_mode),
    )
    return _scenario_response(
        session=session,
        scenario_class=recording.class_name if (reveal or eval_mode) else None,
        message="Blind signal loaded. Ground truth is hidden outside evaluation mode.",
    )


@router.post("/load-mixed", response_model=ScenarioResponse)
def load_mixed(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> ScenarioResponse:
    recordings = get_recordings()
    if not recordings:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset is unavailable on this server",
        )
    try:
        session = session_store.load_mixed(
            session_key,
            recordings,
            target_frames=DEFAULT_TARGET_FRAMES,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return _scenario_response(
        session=session,
        scenario_class="mixed",
        message=(
            f"Mixed flow ready: {session.total_frames} frames in "
            f"{session.segment_count} shuffled segments across six classes."
        ),
    )


@router.post("/upload", response_model=ScenarioResponse)
async def upload(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
    file: Annotated[UploadFile, File(...)],
) -> ScenarioResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload a CSV file",
        )
    raw = await file.read(settings.max_upload_bytes + 1)
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_bytes // 1000} KB limit",
        )
    try:
        frame = parse_uploaded_csv(raw, settings.max_upload_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    session = session_store.load_upload(session_key, frame, file.filename, loop=True)
    return _scenario_response(
        session=session,
        scenario_class=None,
        message=f"Uploaded {file.filename}",
    )


@router.get("/scan", response_model=ScanResponse)
async def scan(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
    db: Annotated[Session, Depends(get_db)],
) -> ScanResponse:
    started = time.perf_counter()
    try:
        engine = get_engine()
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Classifier is unavailable: {exc}",
        ) from exc

    result = session_store.advance(session_key, engine.sequence_length)
    if result is None:
        snapshot = session_store.snapshot(session_key)
        if snapshot.get("active") and snapshot.get("complete"):
            cursor = int(snapshot.get("cursor", 0))
            total = int(snapshot.get("frame_count", 0))
            detail = (
                f"Playback complete at frame {cursor}/{total}. "
                "Toggle mixed flow off or load another scenario to continue."
            )
        else:
            detail = "No active playback session. Load a scenario or upload a CSV."
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=detail,
        )
    session, frame, frame_index, sequence = result
    range_offset_m = session.range_offset(frame_index)
    prediction = await run_in_threadpool(engine.predict, sequence)
    telemetry_data = telemetry(frame, range_offset_m)

    ground_truth = (
        session.ground_truth(frame_index) if session.eval_mode else None
    )
    is_correct = None
    if ground_truth is not None:
        is_correct = prediction.label == ground_truth

    scan_id = None
    if session_store.should_log(session_key, settings.log_interval_seconds):
        try:
            scan_row = create_scan_log(
                db,
                filename=session.filename,
                recording_id=session.recording_id,
                frame_index=frame_index,
                target_class=prediction.label,
                confidence=prediction.confidence,
                is_threat=prediction.is_threat,
                is_uncertain=prediction.is_uncertain,
                probabilities=json.dumps(prediction.probabilities),
                heatmap_json=json.dumps(np.round(frame, 2).tolist()),
                telemetry_json=json.dumps(telemetry_data),
                model_version=prediction.model_version,
                latency_ms=prediction.inference_ms,
                true_label=ground_truth,
                is_correct=is_correct,
                session_id=session_key,
            )
            scan_id = scan_row.id
        except Exception:
            logger.exception("Failed to persist scan history")
            db.rollback()

    latency_ms = (time.perf_counter() - started) * 1000.0
    return ScanResponse(
        status="ok",
        scan_id=scan_id,
        frame_index=frame_index,
        total_frames=session.total_frames,
        recording_id=session.recording_id,
        source=session.source,
        filename=session.filename,
        target_class=prediction.label,
        confidence=prediction.confidence,
        is_threat=prediction.is_threat,
        is_uncertain=prediction.is_uncertain,
        probabilities=prediction.probabilities,
        entropy=prediction.entropy,
        telemetry=telemetry_data,
        heatmap_data=np.round(frame, 3).tolist(),
        ground_truth=ground_truth,
        is_correct=is_correct,
        eval_mode=session.eval_mode,
        model_version=prediction.model_version,
        latency_ms=latency_ms,
        inference_ms=prediction.inference_ms,
        frame_interval_ms=settings.scan_interval_ms,
        range_offset_m=range_offset_m,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/session", response_model=SessionResponse)
def session_state(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> SessionResponse:
    return _session_response(session_key)


@router.post("/session/clear", response_model=SessionResponse)
def clear_session(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> SessionResponse:
    session_store.delete(session_key)
    return _session_response(session_key)


@router.post("/eval-mode", response_model=SessionResponse)
def set_eval_mode(
    body: EvalModeRequest,
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> SessionResponse:
    session = session_store.set_eval_mode(session_key, body.enabled)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No active playback session",
        )
    return _session_response(session_key)


@router.post("/reset", response_model=SessionResponse)
def reset_session(
    user: Annotated[User, Depends(get_current_user)],
    session_key: Annotated[str, Depends(get_session_key)],
) -> SessionResponse:
    session = session_store.reset(session_key)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No active playback session",
        )
    return _session_response(session_key)


@router.get("/history", response_model=list[HistoryItem])
def history(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[HistoryItem]:
    return [
        _history_item(scan)
        for scan in get_recent_scans(db, limit=limit, offset=offset)
    ]


@router.get("/report/{scan_id}")
def report(
    scan_id: int,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    scan_row = get_scan(db, scan_id)
    if scan_row is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    pdf_bytes = generate_pdf_report(scan_row)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="aegis-report-{scan_id}.pdf"'
        },
    )


@router.put("/feedback", response_model=FeedbackResponse)
def feedback(
    body: FeedbackRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> FeedbackResponse:
    scan_row = get_scan(db, body.scan_id)
    if scan_row is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    updated = update_feedback(db, scan_row, body.corrected_label)
    return FeedbackResponse(
        scan_id=updated.id,
        corrected_label=updated.corrected_label or body.corrected_label,
        is_threat=bool(updated.is_threat),
        message="Feedback recorded",
    )


@router.get("/stats", response_model=StatsResponse)
def stats(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> StatsResponse:
    return StatsResponse(**get_stats(db))


@router.get("/model", response_model=ModelInfoResponse)
def model_info(
    user: Annotated[User, Depends(get_current_user)],
) -> ModelInfoResponse:
    try:
        engine = get_engine()
        info = engine.info()
        return ModelInfoResponse(**info)
    except (FileNotFoundError, RuntimeError) as exc:
        return ModelInfoResponse(
            loaded=False,
            metadata={},
            error=str(exc),
        )


@router.get("/recordings")
def recordings(
    user: Annotated[User, Depends(get_current_user)],
    include_list: bool = Query(default=False),
) -> dict:
    summary = catalog_summary()
    if include_list:
        summary["items"] = [
            {
                "key": recording.key,
                "class_name": recording.class_name,
                "recording_id": recording.recording_id,
                "session_group": recording.session_group,
                "frame_count": recording.frame_count,
            }
            for recording in get_recordings().values()
        ]
    return summary
