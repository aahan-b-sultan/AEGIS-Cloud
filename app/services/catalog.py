"""Cached recording catalog for the runtime."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.radar_data import CLASSES, Recording, discover_recordings

settings = get_settings()


@lru_cache(maxsize=1)
def get_recordings() -> dict[str, Recording]:
    return discover_recordings(settings.data_dir)


def refresh_catalog() -> None:
    get_recordings.cache_clear()


def catalog_summary() -> dict:
    recordings = get_recordings()
    counts = {name: 0 for name in CLASSES}
    frames = {name: 0 for name in CLASSES}
    for recording in recordings.values():
        counts[recording.class_name] += 1
        frames[recording.class_name] += recording.frame_count
    return {
        "recordings": len(recordings),
        "frames": sum(frames.values()),
        "by_class": {
            name: {"recordings": counts[name], "frames": frames[name]}
            for name in CLASSES
        },
    }
