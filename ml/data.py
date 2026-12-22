"""Dataset loading with an on-disk frame cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.services.radar_data import (
    LoadedRecording,
    Recording,
    load_frames,
    load_recording,
)

CACHE_VERSION = 1


def _cache_path(cache_dir: Path, recording: Recording) -> Path:
    safe = recording.recording_id.replace("/", "_").replace("\\", "_")
    return cache_dir / recording.class_name / f"{safe}.npy"


def load_cached_recording(recording: Recording, cache_dir: Path) -> LoadedRecording:
    path = _cache_path(cache_dir, recording)
    if path.exists():
        frames = np.load(path, mmap_mode=None)
        if frames.shape[0] == recording.frame_count and frames.shape[1:] == (11, 61):
            return LoadedRecording(recording=recording, frames=frames.astype(np.float32, copy=False))
    frames = load_frames(recording.paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, frames)
    return LoadedRecording(recording=recording, frames=frames)


def load_dataset(
    recordings: dict[str, Recording],
    cache_dir: Path,
    *,
    keys: list[str] | None = None,
    progress: bool = True,
) -> dict[str, LoadedRecording]:
    selected = keys if keys is not None else list(recordings.keys())
    loaded: dict[str, LoadedRecording] = {}
    total = len(selected)
    for i, key in enumerate(selected, 1):
        loaded[key] = load_cached_recording(recordings[key], cache_dir)
        if progress and (i == 1 or i % 10 == 0 or i == total):
            print(f"  loaded {i}/{total} recordings", flush=True)
    return loaded


def load_all_dataset(
    recordings: dict[str, Recording],
    cache_dir: Path,
    *,
    progress: bool = True,
) -> dict[str, LoadedRecording]:
    return load_dataset(recordings, cache_dir, progress=progress)
