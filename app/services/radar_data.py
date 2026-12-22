"""Dataset discovery, validation, splitting, and physical telemetry.

This module is intentionally free of TensorFlow/PyTorch imports so it can be
used by both the runtime API and the offline ML pipeline.
"""

from __future__ import annotations

import io
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Dataset constants (RAD-DAR / RDRD range-Doppler database)
# ---------------------------------------------------------------------------

CLASSES: tuple[str, ...] = ("car", "truck", "cyclist", "human", "drone", "bird")
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
INDEX_TO_CLASS: dict[int, str] = {i: name for name, i in CLASS_TO_INDEX.items()}

RANGE_BINS = 11
DOPPLER_BINS = 61
EXPECTED_SHAPE = (RANGE_BINS, DOPPLER_BINS)

# Published RAD-DAR geometry. These are approximate physical interpretations.
RANGE_WINDOW_M = 9.658
DOPPLER_WINDOW_KMH = 20.0
RANGE_RESOLUTION_M = RANGE_WINDOW_M / RANGE_BINS
DOPPLER_RESOLUTION_KMH = DOPPLER_WINDOW_KMH / DOPPLER_BINS
DOPPLER_CENTER_BIN = (DOPPLER_BINS - 1) / 2.0
NOMINAL_FRAME_INTERVAL_MS = 400

MIN_DBM = -220.0
MAX_DBM = 20.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Recording:
    class_name: str
    recording_id: str
    session_group: str
    paths: tuple[Path, ...]

    @property
    def key(self) -> str:
        return f"{self.class_name}/{self.recording_id}"

    @property
    def frame_count(self) -> int:
        return len(self.paths)


@dataclass
class LoadedRecording:
    recording: Recording
    frames: np.ndarray  # (N, 11, 61), dBm, float32
    offsets: np.ndarray | None = None  # per-frame range origin in metres

    @property
    def label(self) -> int:
        return CLASS_TO_INDEX[self.recording.class_name]

    def __len__(self) -> int:
        return int(self.frames.shape[0])

    def range_offset(self, index: int) -> float:
        if self.offsets is None or index >= len(self.offsets):
            return 0.0
        return float(self.offsets[index])


# ---------------------------------------------------------------------------
# File discovery and loading
# ---------------------------------------------------------------------------


def _numeric_sort_key(path: Path):
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem), stem)
    return (1, stem)


def session_group(recording_id: str) -> str:
    """Group paired recordings such as ``13-49`` and ``13-49p``.

    The public dataset contains several same-session variants (for example
    ``15-55a`` / ``15-55m`` and ``17-09`` / ``17-09p``). Keeping them in the
    same split avoids optimistic evaluation from related captures.
    """

    grouped = re.sub(r"(?<=\d)[A-Za-z]$", "", recording_id.strip())
    return grouped or recording_id.strip()


def discover_recordings(data_dir: Path | str) -> dict[str, Recording]:
    """Return ``{class/recording: Recording}`` for all CSVs under ``data_dir``."""

    data_dir = Path(data_dir)
    if not data_dir.exists():
        return {}

    grouped: dict[tuple[str, str], list[Path]] = {}
    for path in data_dir.rglob("*.csv"):
        rel = path.relative_to(data_dir)
        if len(rel.parts) < 3:
            continue
        class_name = rel.parts[0].lower()
        if class_name not in CLASS_TO_INDEX:
            continue
        recording_id = rel.parts[1]
        grouped.setdefault((class_name, recording_id), []).append(path)

    recordings: dict[str, Recording] = {}
    for (class_name, recording_id), paths in grouped.items():
        rec = Recording(
            class_name=class_name,
            recording_id=recording_id,
            session_group=session_group(recording_id),
            paths=tuple(sorted(paths, key=_numeric_sort_key)),
        )
        recordings[rec.key] = rec
    return dict(sorted(recordings.items()))


def read_csv_matrix(path: Path | str) -> np.ndarray:
    """Read one 11x61 range-Doppler CSV as float32 dBm."""

    df = pd.read_csv(path, header=None)
    matrix = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    if matrix.shape == (DOPPLER_BINS, RANGE_BINS):
        matrix = matrix.T
    if matrix.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Expected {EXPECTED_SHAPE} range-Doppler data, got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("CSV contains NaN or infinite values")
    return matrix


def load_frames(paths: Sequence[Path]) -> np.ndarray:
    """Load a recording into a ``(N, 11, 61)`` float32 array."""

    if not paths:
        raise ValueError("Recording has no frames")
    frames = np.stack([read_csv_matrix(path) for path in paths]).astype(np.float32)
    return frames


def load_recording(recording: Recording) -> LoadedRecording:
    offsets = None
    if recording.paths:
        sidecar = recording.paths[0].parent / "offsets.json"
        if sidecar.exists():
            try:
                values = json.loads(sidecar.read_text())
                if len(values) == len(recording.paths):
                    offsets = np.asarray(values, dtype=np.float32)
            except (ValueError, OSError):
                offsets = None
    return LoadedRecording(
        recording=recording,
        frames=load_frames(recording.paths),
        offsets=offsets,
    )


def load_all_recordings(
    data_dir: Path | str,
    *,
    max_recordings: int | None = None,
) -> dict[str, LoadedRecording]:
    recordings = discover_recordings(data_dir)
    items = list(recordings.items())
    if max_recordings is not None:
        items = items[:max_recordings]
    return {key: load_recording(rec) for key, rec in items}


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------


def parse_uploaded_csv(raw: bytes, max_bytes: int = 2_000_000) -> np.ndarray:
    """Validate an uploaded CSV and return a single 11x61 frame.

    Raises ``ValueError`` with a user-safe message on invalid input.
    """

    if not raw:
        raise ValueError("Uploaded file is empty")
    if len(raw) > max_bytes:
        raise ValueError(f"File exceeds the {max_bytes // 1000} KB limit")

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must be UTF-8 encoded CSV text") from exc

    try:
        df = pd.read_csv(io.StringIO(text), header=None)
    except Exception as exc:  # pandas raises several parser exceptions
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV contains no data")

    # If the first row looks like text, re-read it as a header.
    first_row = df.iloc[0]
    if any(isinstance(value, str) for value in first_row):
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise ValueError(f"Could not parse CSV header: {exc}") from exc

    matrix = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    if matrix.size == 0:
        raise ValueError("CSV contains no numeric data")

    if matrix.shape == (DOPPLER_BINS, RANGE_BINS):
        matrix = matrix.T
    if matrix.shape != EXPECTED_SHAPE:
        raise ValueError(
            "Expected an 11 x 61 range-Doppler matrix "
            f"(or its transpose); received {matrix.shape[0]} x {matrix.shape[1]}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("CSV contains NaN or infinite values")
    if float(np.min(matrix)) < MIN_DBM or float(np.max(matrix)) > MAX_DBM:
        raise ValueError(
            f"Power values must be dBm in [{MIN_DBM:.0f}, {MAX_DBM:.0f}]"
        )
    if float(np.ptp(matrix)) < 0.1:
        raise ValueError("CSV is constant; no usable range-Doppler signal")

    return matrix


# ---------------------------------------------------------------------------
# Leakage-safe splitting
# ---------------------------------------------------------------------------


def make_split(
    recordings: dict[str, Recording],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    """Create a stratified split at the *session group* level.

    All recordings belonging to the same session group land in the same split.
    """

    rng = random.Random(seed)
    by_class: dict[str, dict[str, list[str]]] = {name: {} for name in CLASSES}
    for key, rec in recordings.items():
        by_class[rec.class_name].setdefault(rec.session_group, []).append(key)

    split = {"train": [], "val": [], "test": []}
    group_map: dict[str, list[str]] = {}

    for class_name in CLASSES:
        groups = list(by_class[class_name].items())
        rng.shuffle(groups)
        n_groups = len(groups)
        n_test = max(1, int(round(n_groups * test_fraction))) if n_groups >= 3 else 0
        n_val = max(1, int(round(n_groups * val_fraction))) if n_groups >= 3 else 0
        if n_groups - n_test - n_val < 1:
            n_test = max(0, n_groups - 2)
            n_val = 1 if n_groups >= 2 else 0

        for i, (group, keys) in enumerate(groups):
            if i < n_test:
                target = "test"
            elif i < n_test + n_val:
                target = "val"
            else:
                target = "train"
            split[target].extend(keys)
            group_map[group] = keys

    for target in split:
        split[target] = sorted(split[target])

    def class_counts(keys: Iterable[str]) -> dict[str, int]:
        counts = {name: 0 for name in CLASSES}
        for key in keys:
            counts[recordings[key].class_name] += 1
        return counts

    return {
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "split_unit": "session_group",
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
        "recording_counts": {name: len(keys) for name, keys in split.items()},
        "class_counts": {name: class_counts(keys) for name, keys in split.items()},
        "groups": group_map,
    }


def save_split(split: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")


def load_split(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_leakage(split: dict) -> dict:
    """Return overlaps between train/val/test and group-level overlaps."""

    train, val, test = (set(split[name]) for name in ("train", "val", "test"))
    group_sets = {
        name: {session_group(key.split("/", 1)[1]) for key in split[name]}
        for name in ("train", "val", "test")
    }
    return {
        "recording_overlap": {
            "train_val": sorted(train & val),
            "train_test": sorted(train & test),
            "val_test": sorted(val & test),
        },
        "session_group_overlap": {
            "train_val": sorted(group_sets["train"] & group_sets["val"]),
            "train_test": sorted(group_sets["train"] & group_sets["test"]),
            "val_test": sorted(group_sets["val"] & group_sets["test"]),
        },
    }


# ---------------------------------------------------------------------------
# Playback selection and physical telemetry
# ---------------------------------------------------------------------------


def select_recording(
    recordings: dict[str, Recording],
    *,
    category: str | None = None,
    recording_id: str | None = None,
    allowed_keys: Sequence[str] | None = None,
    min_frames: int = 90,
    max_frames: int = 500,
    rng: random.Random | None = None,
) -> Recording:
    candidates = list(recordings.values())
    if category is not None:
        category = category.lower()
        if category not in CLASS_TO_INDEX:
            raise ValueError(f"Unknown category '{category}'")
        candidates = [r for r in candidates if r.class_name == category]
    if recording_id is not None:
        candidates = [r for r in candidates if r.recording_id == recording_id]
    if allowed_keys is not None:
        allowed = set(allowed_keys)
        candidates = [r for r in candidates if r.key in allowed]
    if not candidates:
        raise ValueError("No matching recordings found")

    preferred = [r for r in candidates if min_frames <= r.frame_count <= max_frames]
    pool = preferred or candidates
    return (rng or random).choice(pool)


def telemetry(frame: np.ndarray, range_offset_m: float = 0.0) -> dict:
    """Derive approximate physical telemetry from one range-Doppler frame."""

    frame = np.asarray(frame, dtype=np.float32)
    if frame.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected {EXPECTED_SHAPE}, got {frame.shape}")

    range_bin, doppler_bin = np.unravel_index(int(np.argmax(frame)), frame.shape)
    peak_dbm = float(frame[range_bin, doppler_bin])
    noise_floor_dbm = float(np.percentile(frame, 20.0))

    # Doppler spread: power-weighted standard deviation across Doppler bins.
    range_profile = frame.max(axis=0).astype(np.float64)
    weights = np.clip(range_profile - noise_floor_dbm, 0.0, None)
    if float(weights.sum()) > 0:
        doppler_indices = np.arange(DOPPLER_BINS, dtype=np.float64)
        mean_bin = float(np.sum(doppler_indices * weights) / weights.sum())
        variance = float(
            np.sum(weights * (doppler_indices - mean_bin) ** 2) / weights.sum()
        )
        doppler_spread_bins = math.sqrt(max(variance, 0.0))
    else:
        doppler_spread_bins = 0.0

    doppler_profile = frame.max(axis=1)
    active_range_bins = int(np.count_nonzero(doppler_profile > noise_floor_dbm + 3.0))

    # Total received power in dBm (sum of linear power across all cells).
    total_power_dbm = float(
        10.0 * np.log10(np.sum(np.power(10.0, frame.astype(np.float64) / 10.0)))
    )

    return {
        "range_bin": int(range_bin),
        "doppler_bin": int(doppler_bin),
        "range_m": round(range_offset_m + (range_bin + 0.5) * RANGE_RESOLUTION_M, 3),
        "radial_velocity_kmh": round(
            (doppler_bin - DOPPLER_CENTER_BIN) * DOPPLER_RESOLUTION_KMH, 2
        ),
        "peak_power_dbm": round(peak_dbm, 2),
        "noise_floor_dbm": round(noise_floor_dbm, 2),
        "snr_proxy_db": round(peak_dbm - noise_floor_dbm, 2),
        "doppler_spread_kmh": round(doppler_spread_bins * DOPPLER_RESOLUTION_KMH, 2),
        "range_extent_m": round(active_range_bins * RANGE_RESOLUTION_M, 2),
        "total_power_dbm": round(total_power_dbm, 2),
        "active_range_bins": active_range_bins,
    }


def recording_summary(recording: Recording) -> dict:
    return {
        "key": recording.key,
        "class_name": recording.class_name,
        "recording_id": recording.recording_id,
        "session_group": recording.session_group,
        "frame_count": recording.frame_count,
        "nominal_frame_interval_ms": NOMINAL_FRAME_INTERVAL_MS,
    }
