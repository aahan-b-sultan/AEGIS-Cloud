"""Build the AEGIS truck class from VIDETEC-2 radar and camera tracks.

Source
------
VIDETEC-2 (Zenodo 17799385, CC-BY-4.0) recorded two infrastructure FMCW
radars at a road intersection together with calibrated camera tracking.
The radar archive only covers the 9 October 2025 12:55-13:32 UTC window, so
the heavy-vehicle corpus is built from the camera tracks inside that window.

Method
------
1. Camera detections with object_class in {5, 6} are heavy vehicles: class 5
   is a 16 m semi-trailer truck, class 6 an 11.5 m truck or bus.
2. A greedy nearest-neighbour association groups detections into coherent
   per-vehicle passes (the tracker does not publish persistent ids).
3. For every radar frame in a pass, a 9.658 m x 20 km/h window is cut around
   the vehicle and resampled to the AEGIS 11 x 61 grid. Because heavy
   vehicles are longer than that window, the chip holds the mid-body
   return plus the trailer/bus edges; the window origin is stored so range
   can be reported absolutely.
4. VIDETEC power is uncalibrated uint16, so each chip is mapped linearly
   from its 20th percentile to -125 dBm and its 99th percentile to -85 dBm.
   This is the documented adaptation already used for the cyclist class.

Usage
-----
    python ml/import_videtec_truck.py \
        --radar <radar_dataset_52.h5> \
        --tracks <tracking_results.tar.gz> \
        --out data_lake
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_videtec import (  # noqa: E402
    FRAME_INTERVAL_MS,
    ORIGIN_E,
    ORIGIN_N,
    RANGE_BINS,
    RANGE_WINDOW_M,
    DOPPLER_BINS,
    DOPPLER_WINDOW_KMH,
    SENSOR_Z,
    MIN_CONTRAST_COUNTS,
    chip_from_frame,
    latlon_to_utm32,
    to_dbm,
)

CLASS_NAME = "truck"
HEAVY_CLASSES = {5, 6}
CLASS_NAMES = {5: "semi_trailer", 6: "truck_or_bus"}
MIN_RANGE_M = 2.0
MAX_RANGE_M = 34.0
MAX_RADIAL_MPS = 8.0
MIN_PASS_FRAMES = 20
MIN_PASS_SECONDS = 8.0
MIN_OBS_SPACING_MS = 350
TRACK_GATE_M = 2.5
TRACK_GATE_PER_S = 10.0


def load_observations(
    tar_path: Path, t_min: int, t_max: int, radar_e: float, radar_n: float
) -> dict[int, list[dict]]:
    """Heavy-vehicle camera detections keyed by camera timestamp in ms."""
    frames: dict[int, list[dict]] = defaultdict(list)
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive:
            if not member.name.endswith(".json"):
                continue
            try:
                cam_ms = int(member.name.rsplit("/", 1)[-1].split(".")[0])
            except ValueError:
                continue
            if not (t_min - 1000 <= cam_ms <= t_max + 1000):
                continue
            payload = json.load(archive.extractfile(member))
            for obj in payload.get("object", []):
                cid = int(obj.get("object_class", -1))
                if cid not in HEAVY_CLASSES:
                    continue
                east, north = latlon_to_utm32(*obj["position_llh"])
                de, dn = float(east) - radar_e, float(north) - radar_n
                slant = math.hypot(math.hypot(de, dn), SENSOR_Z)
                if not (MIN_RANGE_M <= slant <= MAX_RANGE_M):
                    continue
                # Camera frame x=north, y=west -> UTM east = -vy, north = vx.
                ve, vn = -float(obj["velocity"][1]), float(obj["velocity"][0])
                radial = (ve * de + vn * dn) / max(slant, 1e-6)
                if abs(radial) > MAX_RADIAL_MPS:
                    continue
                extent = obj.get("extent") or [0.0, 0.0, 0.0]
                frames[cam_ms].append(
                    {
                        "class": cid,
                        "east": float(east),
                        "north": float(north),
                        "range": slant,
                        "radial": radial,
                        "speed": float(obj.get("speed", 0.0)),
                        "length": float(extent[0]),
                    }
                )
    return frames


def associate(
    radar_ts: np.ndarray, observations: dict[int, list[dict]]
) -> list[list[dict]]:
    """Greedy nearest-neighbour pass extraction over radar frames."""
    cam_ms = np.array(sorted(observations))
    nearest = np.searchsorted(radar_ts, cam_ms)
    nearest = np.clip(nearest, 0, len(radar_ts) - 1)
    prev = np.clip(nearest - 1, 0, len(radar_ts) - 1)
    use_prev = np.abs(radar_ts[prev] - cam_ms) < np.abs(radar_ts[nearest] - cam_ms)
    nearest[use_prev] = prev[use_prev]
    error = np.abs(radar_ts[nearest] - cam_ms)

    # One camera frame per radar frame: keep the closest in time.
    best: dict[int, tuple[float, list[dict]]] = {}
    for idx, cam, err in zip(nearest, cam_ms, error):
        if err > 120:
            continue
        key = int(idx)
        if key not in best or err < best[key][0]:
            best[key] = (float(err), observations[int(cam)])

    passes: list[list[dict]] = []
    active: list[dict] = []

    for frame in sorted(best):
        ts = float(radar_ts[frame])
        detections = best[frame][1]
        if not detections:
            continue
        chosen = None
        if active:
            last = active[-1]
            dt = max(0.0, (ts - last["ts"]) / 1000.0)
            gate = TRACK_GATE_M + TRACK_GATE_PER_S * dt
            best_dist = gate
            for det in detections:
                dist = math.hypot(det["east"] - last["east"], det["north"] - last["north"])
                if dist <= best_dist:
                    best_dist = dist
                    chosen = det
        if chosen is None:
            if active:
                passes.append(active)
            # Start on the longest vehicle available in this frame.
            chosen = max(detections, key=lambda d: d["length"])
            active = []
        active.append({**chosen, "frame": frame, "ts": ts})
    if active:
        passes.append(active)
    return passes


def thin(frames: list[dict]) -> list[dict]:
    """Keep roughly FRAME_INTERVAL_MS spacing regardless of radar jitter."""
    kept, last_ts = [], None
    for item in frames:
        if last_ts is not None and item["ts"] - last_ts < MIN_OBS_SPACING_MS:
            continue
        kept.append(item)
        last_ts = item["ts"]
    return kept


def convert(args) -> None:
    radar_path = Path(args.radar)
    out_root = Path(args.out) / CLASS_NAME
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

        observations = load_observations(
            Path(args.tracks), int(ts[0]), int(ts[-1]), radar_e, radar_n
        )
        print(f"camera frames with heavy vehicles: {len(observations)}")
        passes = associate(ts, observations)
        print(f"associated passes: {len(passes)}")

        manifest = []
        pass_number = 0
        for frames in passes:
            kept = thin(frames)
            span = (kept[-1]["ts"] - kept[0]["ts"]) / 1000.0 if len(kept) > 1 else 0.0
            if len(kept) < MIN_PASS_FRAMES or span < MIN_PASS_SECONDS:
                continue
            pass_number += 1
            start = datetime.fromtimestamp(kept[0]["ts"] / 1000.0, tz=timezone.utc)
            recording_id = (
                f"videtec-truck-{start.strftime('%m%d-%H%M')}-{pass_number:02d}"
                f"{'a' if str(args.sensor_tag) == '51' else 'b'}"
            )
            out_dir = out_root / recording_id
            out_dir.mkdir(parents=True, exist_ok=True)

            written = 0
            offsets = []
            for item in kept:
                rd = rd_map[item["frame"]].astype(np.float64)
                result = chip_from_frame(
                    rd, item["range"], item["radial"], range_res, doppler_res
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
                classes = sorted({CLASS_NAMES[item["class"]] for item in kept})
                manifest.append(
                    {
                        "recording_id": recording_id,
                        "frames": written,
                        "first_utc": start.isoformat(),
                        "source_classes": classes,
                        "median_speed_mps": round(
                            float(np.median([item["speed"] for item in kept])), 3
                        ),
                        "median_range_m": round(
                            float(np.median([item["range"] for item in kept])), 3
                        ),
                    }
                )
                print(
                    f"  {recording_id}: {written} frames "
                    f"{classes} speed={manifest[-1]['median_speed_mps']} m/s"
                )
            else:
                out_dir.rmdir()

    if manifest:
        provenance = {
            "dataset": "VIDETEC-2",
            "doi": "10.5281/zenodo.17799385",
            "license": "CC-BY-4.0",
            "class": CLASS_NAME,
            "source_sensor": radar_path.name,
            "method": (
                "camera object_class in {5,6} (semi-trailer truck, truck/bus); "
                "greedy nearest-neighbour pass association; fixed physical "
                "window around target"
            ),
            "geometry": {
                "range_window_m": RANGE_WINDOW_M,
                "doppler_window_kmh": DOPPLER_WINDOW_KMH,
                "grid": [RANGE_BINS, DOPPLER_BINS],
                "frame_interval_ms": FRAME_INTERVAL_MS,
                "min_range_m": MIN_RANGE_M,
                "max_range_m": MAX_RANGE_M,
                "max_radial_mps": MAX_RADIAL_MPS,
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
