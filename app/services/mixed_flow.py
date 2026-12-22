"""Assemble long mixed-entity streams from recorded range-Doppler frames.

The stream is built in memory only: real frames from every trained class are
stitched into shuffled segments so the console can simulate a continuous
six-class traffic scene without writing new files to the dataset.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping

import numpy as np

from app.services.radar_data import CLASSES, LoadedRecording

DEFAULT_TARGET_FRAMES = 1_500
MIN_SEGMENT_FRAMES = 6
MAX_SEGMENT_FRAMES = 14


@dataclass(frozen=True)
class MixedSegment:
    class_name: str
    recording_id: str
    start_frame: int
    frame_count: int


@dataclass(frozen=True)
class MixedStream:
    stream_id: str
    frames: np.ndarray
    offsets: np.ndarray
    labels: tuple[str, ...]
    segments: tuple[MixedSegment, ...]

    @property
    def frame_count(self) -> int:
        return int(self.frames.shape[0])


def assemble_mixed_stream(
    loaded: Mapping[str, LoadedRecording],
    *,
    target_frames: int = DEFAULT_TARGET_FRAMES,
    rng: random.Random | None = None,
) -> MixedStream:
    """Stitch shuffled contiguous windows from one recording per class."""

    missing = [name for name in CLASSES if name not in loaded]
    if missing:
        raise ValueError(f"Mixed flow is missing classes: {', '.join(missing)}")

    rng = rng or random.Random()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    stream_id = f"mix-{stamp}-{rng.randrange(0x10000):04x}"

    frame_parts: list[np.ndarray] = []
    offset_parts: list[np.ndarray] = []
    labels: list[str] = []
    segments: list[MixedSegment] = []
    total = 0
    last_class: str | None = None

    while total < target_frames:
        order = list(CLASSES)
        rng.shuffle(order)
        if last_class is not None and order[0] == last_class:
            swap = rng.randrange(1, len(order))
            order[0], order[swap] = order[swap], order[0]

        for class_name in order:
            recording = loaded[class_name]
            available = len(recording)
            if available < 3:
                continue
            size = rng.randint(
                min(MIN_SEGMENT_FRAMES, available),
                min(MAX_SEGMENT_FRAMES, available),
            )
            start = rng.randint(0, available - size)
            frame_parts.append(recording.frames[start : start + size])
            if recording.offsets is not None:
                offset_parts.append(
                    np.asarray(
                        recording.offsets[start : start + size], dtype=np.float32
                    )
                )
            else:
                offset_parts.append(np.zeros(size, dtype=np.float32))
            labels.extend([class_name] * size)
            segments.append(
                MixedSegment(
                    class_name=class_name,
                    recording_id=recording.recording.recording_id,
                    start_frame=total,
                    frame_count=size,
                )
            )
            total += size
            last_class = class_name
            if total >= target_frames:
                break

    frames = np.concatenate(frame_parts).astype(np.float32, copy=False)
    offsets = np.concatenate(offset_parts).astype(np.float32, copy=False)
    return MixedStream(
        stream_id=stream_id,
        frames=frames,
        offsets=offsets,
        labels=tuple(labels),
        segments=tuple(segments),
    )
