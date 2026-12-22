"""Public health endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.schemas.radar import HealthResponse
from app.services.catalog import catalog_summary

router = APIRouter(tags=["system"])
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    info = getattr(request.app.state, "engine_info", {}) or {}
    summary = catalog_summary()
    started_at = getattr(request.app.state, "started_at", time.time())
    return HealthResponse(
        status="ok" if info.get("loaded") else "degraded",
        environment=settings.environment,
        model_loaded=bool(info.get("loaded")),
        model_version=info.get("model_version"),
        provider=info.get("provider"),
        dataset_recordings=int(summary["recordings"]),
        dataset_frames=int(summary["frames"]),
        uptime_seconds=round(time.time() - started_at, 1),
    )
