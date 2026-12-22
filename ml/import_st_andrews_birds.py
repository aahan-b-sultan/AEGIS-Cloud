"""Build the AEGIS bird class from the St Andrews 24 GHz bird recordings.

Source
------
MathWorks published the University of St Andrews 24 GHz drone-and-bird
measurement set (CC-BY-4.0, Zenodo 10.5281/zenodo.18507635) as MATLAB v7.3
files under ``bird24GHz/``. Each file is one species flight: 64 chirps x 512
fast-time samples per coherent processing interval (CPI), 0.2 ms PRI,
0.6 m range resolution, 24 GHz carrier.

Method
------
1. Per CPI: remove the per-chirp mean, Hann-window along fast time, FFT and
   keep the positive range half (256 bins, 0.6 m/bin).
2. Doppler: Hann-window across the 64 chirps, FFT and fftshift. The source
   samples are real-valued, so the Doppler spectrum is conjugate symmetric:
   radial direction is not recoverable and the chip is built from the
   positive-velocity half (a documented physical limitation).
3. Target range: the strongest *moving* return (|v| >= 1 m/s) between 12 m
   and 95 m. This rejects the strong fixed clutter at 0-5 m and the site
   clutter band beyond 100 m that would otherwise dominate.
4. A 9.658 m x 20 km/h window is cut around the target and resampled to the
   AEGIS 11 x 61 grid; the window origin is stored per frame.
5. Frames are taken every 31 CPIs (31 x 12.8 ms = 397 ms) to match the
   AEGIS 400 ms scan cadence.
6. Power is uncalibrated, so each chip is mapped linearly from its 20th
   percentile to -125 dBm and its 99th percentile to -85 dBm (the same
   documented adaptation used for the VIDETEC classes).

Usage
-----
    python ml/import_st_andrews_birds.py \
        --source <extracted bird24GHz directory> \
        --out data_lake
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import median_filter

RANGE_BINS = 11
DOPPLER_BINS = 61
RANGE_WINDOW_M = 9.658
DOPPLER_WINDOW_KMH = 20.0
FRAME_INTERVAL_MS = 400
MIN_RANGE_M = 12.0
MAX_RANGE_M = 95.0
MIN_V_MPS = 1.0
MIN_PROMINENCE_DB = 5.0
MIN_CONTRAST_DB = 12.0
MIN_FRAMES = 5
STRIDE_CPIS = 31
C_LIGHT = 299_792_458.0


def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """Normalised overlap matrix that area-averages n_in samples into n_out."""
    edges = np.linspace(0.0, n_in, n_out + 1)
    weights = np.zeros((n_out, n_in))
    for row in range(n_out):
        start, end = edges[row], edges[row + 1]
        for col in range(int(np.floor(start)), int(np.ceil(end))):
            if col >= n_in:
                break
            overlap = min(end, col + 1) - max(start, col)
            if overlap > 0:
                weights[row, col] = overlap / (end - start)
    return weights


def to_dbm(db: np.ndarray) -> np.ndarray | None:
    """Map arbitrary dB units onto the RAD-DAR dBm span."""
    low, high = np.percentile(db, [20, 99])
    if high - low < MIN_CONTRAST_DB:
        return None
    dbm = -125.0 + (db - low) * (40.0 / (high - low))
    return np.clip(dbm, -145.0, -55.0)


def process_file(path: Path) -> tuple[list[np.ndarray], list[float], dict]:
    """Return chips, range offsets and a per-file summary."""
    with h5py.File(path, "r") as handle:
        cube = np.asarray(handle["cpis"], dtype=np.float64)
        pri = float(handle["pri"][()][0, 0])
        carrier = float(handle["operatingFrequency"][()][0, 0])
        range_res = float(handle["rangeRes"][()][0, 0])
        name = "".join(chr(int(ch)) for ch in handle["bird"][()]).strip()
        comments = "".join(chr(int(ch)) for ch in handle["comments"][()]).strip()

    lam = C_LIGHT / carrier
    n_chirps, n_samples, n_cpi = cube.shape
    block = cube.transpose(2, 1, 0)
    block -= block.mean(axis=2, keepdims=True)
    w_fast = np.hanning(n_samples)
    rf = np.fft.fft(block * w_fast[None, :, None], axis=1)[:, : n_samples // 2, :]
    w_slow = np.hanning(n_chirps)
    rd = np.fft.fftshift(np.fft.fft(rf * w_slow[None, None, :], axis=2), axes=2)
    power = np.abs(rd) ** 2 / (n_samples * n_chirps) ** 2
    vel = np.fft.fftshift(np.fft.fftfreq(n_chirps, d=pri)) * lam / 2.0
    positive = vel >= 0.0
    pos_power = power[:, :, positive]
    pos_vel = vel[positive]
    moving = power[:, :, np.abs(vel) >= MIN_V_MPS].sum(axis=2)
    moving_db = 10.0 * np.log10(moving + 1e-12)
    background = median_filter(moving_db, size=(1, 21))
    residual = moving_db - background

    lo = int(MIN_RANGE_M / range_res)
    hi = int(MAX_RANGE_M / range_res) + 1
    seg = residual[:, lo:hi]
    peak_idx = np.argmax(seg, axis=1)
    prominence = np.take_along_axis(seg, peak_idx[:, None], axis=1)[:, 0]
    target_bin = peak_idx + lo

    half_range = 0.5 * RANGE_WINDOW_M / range_res
    half_doppler = 0.5 * (DOPPLER_WINDOW_KMH / 3.6) / (pos_vel[1] - pos_vel[0])

    chips: list[np.ndarray] = []
    offsets: list[float] = []
    rejected = {"prominence": 0, "contrast": 0, "empty": 0}
    last_cpi = -10**9
    for cpi in range(n_cpi):
        if cpi - last_cpi < STRIDE_CPIS:
            continue
        if prominence[cpi] < MIN_PROMINENCE_DB:
            rejected["prominence"] += 1
            continue
        rng_bin = int(target_bin[cpi])
        rng_m = rng_bin * range_res
        # Strongest positive-half Doppler at the target range (+-1 bin).
        row = pos_power[cpi, max(0, rng_bin - 1) : rng_bin + 2].sum(axis=0)
        v_peak = float(pos_vel[int(np.argmax(row))])
        v_peak = min(v_peak, pos_vel[-1] - half_doppler * (pos_vel[1] - pos_vel[0]))

        r0 = int(np.floor(rng_bin - half_range))
        r1 = int(np.ceil(rng_bin + half_range))
        d_center = v_peak / (pos_vel[1] - pos_vel[0])
        d0 = int(np.floor(d_center - half_doppler))
        d1 = int(np.ceil(d_center + half_doppler))

        pad = ((max(0, -r0), max(0, r1 - (pos_power.shape[1] - 1))),
               (max(0, -d0), max(0, d1 - (pos_power.shape[2] - 1))))
        crop = pos_power[
            cpi,
            max(r0, 0) : min(r1 + 1, pos_power.shape[1]),
            max(d0, 0) : min(d1 + 1, pos_power.shape[2]),
        ]
        if crop.size == 0:
            rejected["empty"] += 1
            continue
        if any(pad[0] + pad[1]):
            fill = float(np.median(crop))
            crop = np.pad(crop, pad, mode="constant", constant_values=fill)
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            rejected["empty"] += 1
            continue

        reduced = area_weights(crop.shape[0], RANGE_BINS) @ crop
        src = np.linspace(0.0, 1.0, reduced.shape[1])
        dst = np.linspace(0.0, 1.0, DOPPLER_BINS)
        resampled = np.empty((RANGE_BINS, DOPPLER_BINS))
        for r in range(RANGE_BINS):
            resampled[r] = np.interp(dst, src, reduced[r])
        db = 10.0 * np.log10(resampled + 1e-12)
        dbm = to_dbm(db)
        if dbm is None:
            rejected["contrast"] += 1
            continue
        chips.append(dbm)
        offsets.append(round(rng_m - 0.5 * RANGE_WINDOW_M, 4))
        last_cpi = cpi

    summary = {
        "species": name or path.stem,
        "comments": comments,
        "cpis": n_cpi,
        "duration_s": round(n_cpi * n_chirps * pri, 3),
        "frames": len(chips),
        "rejected": rejected,
        "prominence_db_median": round(
            float(np.median(prominence[prominence >= MIN_PROMINENCE_DB])), 2
        )
        if (prominence >= MIN_PROMINENCE_DB).any()
        else 0.0,
    }
    return chips, offsets, summary


def convert(args) -> None:
    source = Path(args.source)
    files = sorted(source.glob("*.mat"))
    if not files:
        raise SystemExit(f"no .mat files under {source}")
    out_root = Path(args.out) / "bird"
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = []
    for path in files:
        chips, offsets, summary = process_file(path)
        recording_id = f"standrews-{path.stem.lower().replace('_', '-')}"
        if summary["frames"] < MIN_FRAMES:
            print(f"  skip {recording_id}: only {summary['frames']} frames")
            continue
        out_dir = out_root / recording_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, chip in enumerate(chips):
            np.savetxt(out_dir / f"{i:05d}.csv", chip, delimiter=",", fmt="%.3f")
        (out_dir / "offsets.json").write_text(json.dumps(offsets))
        manifest.append({"recording_id": recording_id, **summary})
        print(
            f"  {recording_id}: {summary['frames']} frames, "
            f"{summary['duration_s']} s, prominence "
            f"{summary['prominence_db_median']} dB"
        )

    provenance = {
        "dataset": "St Andrews 24 GHz drone and bird measurements (MathWorks release)",
        "doi": "10.5281/zenodo.18507635",
        "license": "CC-BY-4.0",
        "class": "bird",
        "source_files": [p.name for p in files],
        "method": (
            "per-CPI range FFT (0.6 m/bin) and 64-chirp Doppler FFT; target is "
            "the strongest moving return (|v|>=1 m/s) between 12 m and 95 m; "
            "9.658 m x 20 km/h chip around the target"
        ),
        "geometry": {
            "range_window_m": RANGE_WINDOW_M,
            "doppler_window_kmh": DOPPLER_WINDOW_KMH,
            "grid": [RANGE_BINS, DOPPLER_BINS],
            "frame_interval_ms": FRAME_INTERVAL_MS,
            "stride_cpis": STRIDE_CPIS,
            "source_range_resolution_m": 0.6,
            "source_doppler_resolution_mps": 0.488,
        },
        "limitations": (
            "source samples are real-valued, so Doppler is folded: radial "
            "direction is not recoverable and the chip is built from the "
            "positive-velocity half"
        ),
        "power_adaptation": "p20 -> -125 dBm, p99 -> -85 dBm per chip",
        "recordings": manifest,
    }
    (out_root / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2))
    print(f"recordings={len(manifest)} frames={sum(m['frames'] for m in manifest)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data_lake")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
