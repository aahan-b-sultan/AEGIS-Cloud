"""Shared numpy preprocessing so training and inference stay identical."""

from __future__ import annotations

import numpy as np

DEFAULT_ABS_MIN = -145.0
DEFAULT_ABS_MAX = -55.0


def normalize_frame(
    frame: np.ndarray,
    abs_min: float = DEFAULT_ABS_MIN,
    abs_max: float = DEFAULT_ABS_MAX,
) -> np.ndarray:
    """Return two channels: per-frame min-max and absolute dBm scaling."""

    frame = np.asarray(frame, dtype=np.float32)
    local_min = float(frame.min())
    local_max = float(frame.max())
    local = (frame - local_min) / max(local_max - local_min, 1e-6)
    absolute = (frame - abs_min) / (abs_max - abs_min)
    absolute = np.clip(absolute, 0.0, 1.0)
    return np.stack([local, absolute], axis=0).astype(np.float32)


def normalize_sequence(
    sequence: np.ndarray,
    abs_min: float = DEFAULT_ABS_MIN,
    abs_max: float = DEFAULT_ABS_MAX,
) -> np.ndarray:
    """Normalize ``(T, 11, 61)`` into ``(2*T, 11, 61)``."""

    sequence = np.asarray(sequence, dtype=np.float32)
    channels = [normalize_frame(frame, abs_min, abs_max) for frame in sequence]
    return np.concatenate(channels, axis=0).astype(np.float32)


def _shift_2d(array: np.ndarray, shift: int, axis: int, fill: float) -> np.ndarray:
    out = np.full_like(array, fill)
    if shift == 0:
        out[:] = array
    elif axis == 1:
        if shift > 0:
            out[shift:, :] = array[:-shift, :]
        else:
            out[:shift, :] = array[-shift:, :]
    else:
        if shift > 0:
            out[:, shift:] = array[:, :-shift]
        else:
            out[:, :shift] = array[:, -shift:]
    return out


def augment_sequence(sequence: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physics-aware augmentation for range-Doppler frames."""

    seq = np.asarray(sequence, dtype=np.float32).copy()

    # Global power offset (calibration / RCS variation).
    seq += float(rng.uniform(-2.0, 2.0))

    # Receiver noise.
    seq += rng.normal(0.0, float(rng.uniform(0.0, 1.0)), size=seq.shape).astype(
        np.float32
    )

    # Doppler shift, shared across the sequence so motion stays coherent.
    doppler_shift = int(rng.integers(-3, 4))
    if doppler_shift:
        fill = float(np.percentile(seq, 10.0))
        seq = np.stack(
            [_shift_2d(frame, doppler_shift, axis=1, fill=fill) for frame in seq],
            axis=0,
        )

    # Small range shift.
    range_shift = int(rng.integers(-1, 2))
    if range_shift:
        fill = float(np.percentile(seq, 10.0))
        seq = np.stack(
            [_shift_2d(frame, range_shift, axis=0, fill=fill) for frame in seq],
            axis=0,
        )

    # Occasional dropout / fading on one frame.
    if seq.shape[0] > 1 and rng.random() < 0.2:
        index = int(rng.integers(0, seq.shape[0]))
        seq[index] -= float(rng.uniform(2.0, 6.0))

    return seq.astype(np.float32)
