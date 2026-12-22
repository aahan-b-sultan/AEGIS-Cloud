"""Build the AEGIS cyclist class from VIDETEC-2 radar and camera tracks.

Source
------
VIDETEC-2 (Zenodo 17799385, CC-BY-4.0) recorded two infrastructure FMCW
radars at a road intersection together with calibrated camera tracking.
Only the 9 October 2025 session overlaps the published cyclist slot.

Method
------
1. Camera tracks (object_class == 3) give the cyclist position and velocity.
2. For every radar frame with a tracked cyclist, a 9.658 m x 20 km/h window
   is cut around the target and resampled to the AEGIS 11 x 61 grid.
3. The window origin is stored per frame so range can be reported absolutely.
4. VIDETEC power is uncalibrated uint16, so each chip is mapped linearly from
   its 20th percentile to -125 dBm and its 99th percentile to -85 dBm. This is
   a documented domain adaptation; relative dynamics are preserved.

Usage
-----
    python ml/import_videtec.py \
        --radar <radar_dataset_52.h5> \
        --tracks <tracking_results.tar.gz> \
        --out data_lake
"""

from __future__ import annotations

import argparse
import json
import math
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

RANGE_BINS = 11
DOPPLER_BINS = 61
RANGE_WINDOW_M = 9.658
DOPPLER_WINDOW_KMH = 20.0
FRAME_INTERVAL_MS = 400
MIN_RANGE_M = 2.0
MAX_RANGE_M = 36.0
MAX_RADIAL_MPS = DOPPLER_WINDOW_KMH / 3.6 / 2.0
MIN_CYCLIST_SPEED_MPS = 1.0
MAX_TIME_GAP_S = 30.0
MIN_PASS_FRAMES = 20
MIN_CONTRAST_COUNTS = 15.0

# Intersection local frame.  Camera tracks use x=north, y=west; the radar
# sensor position is given in x=east, y=north.
ORIGIN_E = 695310.5
ORIGIN_N = 5347376.094
SENSOR_Z = 4.5


def latlon_to_utm32(lat, lon):
    """WGS84 geodetic to UTM zone 32N easting/northing in metres."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    lon0 = math.radians(9.0)
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    t = np.tan(lat) ** 2
    c = ep2 * np.cos(lat) ** 2
    aa = np.cos(lat) * (lon - lon0)
    m = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * lat
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * lat)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * lat)
        - (35 * e2**3 / 3072) * np.sin(6 * lat)
    )
    east = k0 * n * (
        aa
        + (1 - t + c) * aa**3 / 6
        + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * aa**5 / 120
    ) + 500_000.0
    north = k0 * (
        m
        + n
        * np.tan(lat)
        * (
            aa**2 / 2
            + (5 - t + 9 * c + 4 * c**2) * aa**4 / 24
            + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * aa**6 / 720
        )
    )
    return east, north


def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """Normalised overlap matrix that area-averages n_in samples into n_out."""
    edges = np.linspace(0.0, n_in, n_out + 1)
    weights = np.zeros((n_out, n_in))
    for row in range(n_out):
        start, end = edges[row], edges[row + 1]
        for col in range(int(math.floor(start)), int(math.ceil(end))):
            if col >= n_in:
                break
            overlap = min(end, col + 1) - max(start, col)
            if overlap > 0:
                weights[row, col] = overlap / (end - start)
    return weights


def fill_dead_columns(crop: np.ndarray) -> np.ndarray:
    """Interpolate columns that are entirely zero (DC/clutter notch)."""
    filled = crop.astype(np.float64).copy()
    dead = np.max(filled, axis=0) <= 0.0
    if not dead.any():
        return filled
    good = np.where(~dead)[0]
    if len(good) < 2:
        return filled
    all_cols = np.arange(filled.shape[1])
    for row in range(filled.shape[0]):
        filled[row, dead] = np.interp(all_cols[dead], good, filled[row, good])
    return filled


def chip_from_frame(
    rd: np.ndarray,
    rng_m: float,
    vrad_mps: float,
    range_res_m: float,
    doppler_res_mps: float,
) -> tuple[np.ndarray, float] | None:
    """Cut and resample a fixed physical window around the target."""
    n_range, n_doppler = rd.shape
    half_range_bins = 0.5 * RANGE_WINDOW_M / range_res_m
    half_doppler_bins = 0.5 * MAX_RADIAL_MPS / doppler_res_mps

    center_range = rng_m / range_res_m
    center_doppler = n_doppler / 2.0 + vrad_mps / doppler_res_mps

    r0 = int(math.floor(center_range - half_range_bins))
    r1 = int(math.ceil(center_range + half_range_bins))
    d0 = int(math.floor(center_doppler - half_doppler_bins))
    d1 = int(math.ceil(center_doppler + half_doppler_bins))

    pad_r0, pad_d0 = max(0, -r0), max(0, -d0)
    pad_r1 = max(0, r1 - (n_range - 1))
    pad_d1 = max(0, d1 - (n_doppler - 1))
    crop = rd[
        max(r0, 0) : min(r1 + 1, n_range),
        max(d0, 0) : min(d1 + 1, n_doppler),
    ]
    if crop.size == 0:
        return None
    if any((pad_r0, pad_d0, pad_r1, pad_d1)):
        crop = np.pad(
            crop,
            ((pad_r0, pad_r1), (pad_d0, pad_d1)),
            mode="constant",
            constant_values=0.0,
        )
    crop = fill_dead_columns(crop)

    range_weights = area_weights(crop.shape[0], RANGE_BINS)
    reduced = range_weights @ crop
    src = np.linspace(0.0, 1.0, reduced.shape[1])
    dst = np.linspace(0.0, 1.0, DOPPLER_BINS)
    resampled = np.empty((RANGE_BINS, DOPPLER_BINS))
    for row in range(RANGE_BINS):
        resampled[row] = np.interp(dst, src, reduced[row])

    offset_m = rng_m - 0.5 * RANGE_WINDOW_M
    return resampled, offset_m


def to_dbm(chip: np.ndarray) -> np.ndarray | None:
    """Map arbitrary uint16 units onto the RAD-DAR dBm span."""
    low, high = np.percentile(chip, [20, 99])
    if high - low < MIN_CONTRAST_COUNTS:
        return None
    dbm = -125.0 + (chip - low) * (40.0 / (high - low))
    return np.clip(dbm, -145.0, -55.0)


def load_tracks(tar_path: Path) -> dict[int, list[dict]]:
    """Return radar-frame candidates keyed by camera timestamp in ms."""
    frames: dict[int, list[dict]] = defaultdict(list)
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive:
            if not member.name.endswith(".json"):
                continue
            try:
                cam_ms = int(member.name.rsplit("/", 1)[-1].split(".")[0])
            except ValueError:
                continue
            payload = json.load(archive.extractfile(member))
            for obj in payload.get("object", []):
                if int(obj.get("object_class", -1)) != 3:
                    continue
                if float(obj.get("speed", 0.0)) < MIN_CYCLIST_SPEED_MPS:
                    continue
                lat, lon = obj["position_llh"]
                east, north = latlon_to_utm32(lat, lon)
                frames[cam_ms].append(
                    {
                        "id": obj.get("id"),
                        "east": float(east),
                        "north": float(north),
                        "vx": float(obj["velocity"][0]),
                        "vy": float(obj["velocity"][1]),
                        "speed": float(obj["speed"]),
                    }
                )
    return frames


def select_target(
    objects: list[dict], radar_e: float, radar_n: float
) -> tuple[float, float] | None:
    """Pick the nearest tracked cyclist and compute slant range / radial speed."""
    best = None
    for obj in objects:
        de, dn = obj["east"] - radar_e, obj["north"] - radar_n
        horiz = math.hypot(de, dn)
        slant = math.hypot(horiz, SENSOR_Z)
        if not (MIN_RANGE_M <= slant <= MAX_RANGE_M):
            continue
        # Camera frame x=north, y=west -> UTM east = -vy, north = vx.
        ve, vn = -obj["vy"], obj["vx"]
        radial = (ve * de + vn * dn) / max(slant, 1e-6)
        if abs(radial) > MAX_RADIAL_MPS:
            continue
        if best is None or slant < best[0]:
            best = (slant, radial)
    return best


def convert(args) -> None:
    radar_path = Path(args.radar)
    tracks = load_tracks(Path(args.tracks))
    out_root = Path(args.out) / "cyclist"
    out_root.mkdir(parents=True, exist_ok=True)

    with h5py.File(radar_path, "r") as handle:
        ts = handle["frames/timestamp"][:].astype(np.int64)
        rd_map = handle["frames/rd_map"]
        attrs = dict(handle["radar_params"].attrs)
        sensor = dict(handle["sensor"].attrs)
        range_res = float(attrs["range_resolution_m"])
        doppler_res = float(attrs["doppler_resolution_mps"])
        sensor_xy = np.asarray(sensor["position_xyz_m"], dtype=float)
        radar_e = ORIGIN_E + sensor_xy[0]
        radar_n = ORIGIN_N + sensor_xy[1]
        print(
            f"radar {radar_path.name}: {len(ts)} frames, "
            f"{rd_map.shape[1]}x{rd_map.shape[2]}, "
            f"range_res={range_res} m, doppler_res={doppler_res} m/s"
        )

        cam_ms = np.array(sorted(tracks))
        nearest = np.searchsorted(ts, cam_ms)
        nearest = np.clip(nearest, 0, len(ts) - 1)
        # also consider the previous frame
        prev = np.clip(nearest - 1, 0, len(ts) - 1)
        use_prev = np.abs(ts[prev] - cam_ms) < np.abs(ts[nearest] - cam_ms)
        nearest[use_prev] = prev[use_prev]
        error = np.abs(ts[nearest] - cam_ms)
        valid = error <= 120

        candidates: dict[int, dict] = {}
        for idx, cam in zip(nearest[valid], cam_ms[valid]):
            target = select_target(tracks[int(cam)], radar_e, radar_n)
            if target is None:
                continue
            slant, radial = target
            candidates[int(idx)] = {
                "range": slant,
                "radial": radial,
                "cam_ms": int(cam),
            }

        print(f"matched camera frames: {len(candidates)}")

        ordered = sorted(candidates)
        step = max(1, int(round(FRAME_INTERVAL_MS / 1000.0 / np.median(np.diff(ts) / 1000.0))))
        kept = ordered[::step]

        passes: list[list[int]] = []
        current: list[int] = []
        for frame in kept:
            if current and (ts[frame] - ts[current[-1]]) / 1000.0 > MAX_TIME_GAP_S:
                passes.append(current)
                current = []
            current.append(frame)
        if current:
            passes.append(current)

        manifest = []
        pass_number = 0
        for frames in passes:
            if len(frames) < MIN_PASS_FRAMES:
                continue
            pass_number += 1
            start = datetime.fromtimestamp(ts[frames[0]] / 1000.0, tz=timezone.utc)
            start = start.astimezone(timezone.utc)
            recording_id = (
                f"videtec-{start.strftime('%m%d-%H%M')}-{pass_number:02d}"
                f"{'a' if str(args.sensor_tag) == '51' else 'b'}"
            )
            out_dir = out_root / recording_id
            out_dir.mkdir(parents=True, exist_ok=True)

            written = 0
            offsets = []
            for frame in frames:
                info = candidates[frame]
                rd = rd_map[frame].astype(np.float64)
                result = chip_from_frame(
                    rd, info["range"], info["radial"], range_res, doppler_res
                )
                if result is None:
                    continue
                chip, offset = result
                dbm = to_dbm(chip)
                if dbm is None:
                    continue
                np.savetxt(out_dir / f"{written:05d}.csv", dbm, delimiter=",", fmt="%.3f")
                offsets.append(round(offset, 4))
                written += 1

            if written:
                (out_dir / "offsets.json").write_text(json.dumps(offsets))
                manifest.append(
                    {
                        "recording_id": recording_id,
                        "frames": written,
                        "first_utc": start.isoformat(),
                    }
                )
                print(f"  {recording_id}: {written} frames")

    if manifest:
        provenance = {
            "dataset": "VIDETEC-2",
            "doi": "10.5281/zenodo.17799385",
            "license": "CC-BY-4.0",
            "class": "cyclist",
            "source_sensor": radar_path.name,
            "method": "camera object_class=3 tracks; fixed physical window around target",
            "geometry": {
                "range_window_m": RANGE_WINDOW_M,
                "doppler_window_kmh": DOPPLER_WINDOW_KMH,
                "grid": [RANGE_BINS, DOPPLER_BINS],
                "frame_interval_ms": FRAME_INTERVAL_MS,
            },
            "power_adaptation": "p20 -> -125 dBm, p99 -> -85 dBm per chip",
            "recordings": manifest,
        }
        (out_root / f"PROVENANCE_s{args.sensor_tag}.json").write_text(
            json.dumps(provenance, indent=2)
        )
    print(f"recordings={len(manifest)} frames={sum(m['frames'] for m in manifest)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--radar", required=True)
    parser.add_argument("--tracks", required=True)
    parser.add_argument("--out", default="data_lake")
    parser.add_argument("--sensor-tag", default="52")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
