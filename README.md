---
title: AEGIS Radar System
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# AEGIS — Range–Doppler Digital Twin

AEGIS is a final-year CSE major project that simulates a radar digital twin and
classifies what it sees from range–Doppler signatures. It replays real recorded
radar frames, runs a compact ONNX classifier at interactive latency, explains the
physical measurement, and records an auditable scan history with PDF reports.

![AEGIS operational dashboard](docs/dashboard.png)

## At a glance

| | |
|---|---|
| **Task** | 6-class entity classification: car, truck, cyclist, human, drone, bird |
| **Input** | 3 consecutive range–Doppler frames, 11 range bins × 61 Doppler bins |
| **Model input** | 6 channels × 11 × 61 (per-frame normalized + absolute dBm) |
| **Dataset** | RAD-DAR / RDRD, VIDETEC-2, and St Andrews 24 GHz bird measurements |
| **Data size** | 19,854 frames from 110 recordings |
| **Model** | Compact PyTorch CNN, 289,094 parameters |
| **Held-out accuracy** | **94.93%** on 2,862 unseen frames from 16 unseen recordings |
| **Macro F1** | **0.9131** |
| **Calibrated operation** | 96.82% accuracy on accepted frames at 94.5% coverage |
| **Runtime** | ONNX Runtime, CUDA on the dev laptop, CPU fallback for cloud |
| **Inference latency** | 0.38 ms median at batch 1 on CPU; 1.02 ms batch-32 on RTX 4050 (CUDA) |

## What this project actually does

AEGIS is a **range–Doppler signature classifier and playback simulator**, not a
live radar and not a raw I/Q pipeline.

- Each CSV frame is an 11 × 61 matrix of received power in dBm.
- The 11 rows are **range bins** across a 9.658 m window.
- The 61 columns are **Doppler bins** across a 20 km/h window.
- The app replays a recording frame by frame, classifies a causal 3-frame window,
  estimates range/velocity/SNR-style telemetry, and streams the result to a
  browser dashboard.
- In evaluation mode the ground-truth recording label is revealed and correctness
  is stored, so the demo can report real accuracy rather than a scripted result.

It does **not** claim to process raw I/Q samples, perform CFAR tracking, or produce
a time–frequency micro-Doppler spectrogram. The correct description is
**sequence-aware range–Doppler classification**.

## Dataset

The corpus combines three public range–Doppler sources. Car, drone, and human
frames come from **RAD-DAR / RDRD**, the same data used by the DopplerNet work
(IET Radar, Sonar & Navigation, 2020). Truck and cyclist frames come from
**VIDETEC-2** (Zenodo record 17799385, CC-BY-4.0), an infrastructure-mounted
77 GHz FMCW radar at an urban intersection, labelled from its synchronised
camera tracker. Bird frames come from the **University of St Andrews 24 GHz
drone-and-bird measurements** released through MathWorks (CC-BY-4.0).

| Class | Source | Recordings | Frames |
|---|---|---:|---:|
| Car | RAD-DAR | 27 | 5,720 |
| Truck | VIDETEC-2 | 18 | 1,788 |
| Cyclist | VIDETEC-2 | 6 | 487 |
| Human | RAD-DAR | 32 | 6,700 |
| Drone | RAD-DAR | 21 | 5,065 |
| Bird | St Andrews 24 GHz | 6 | 94 |
| **Total** | | **110** | **19,854** |

Published geometry:

- Range window: 9.658 m over 11 bins (~0.878 m/bin)
- Doppler window: 20 km/h over 61 bins (~0.328 km/h/bin)
- Nominal frame interval: 400 ms
- Values: received power in dBm

### Cyclist adaptation

VIDETEC-2 stores 128 × 256 range–Doppler maps with 0.318 m range resolution and
0.17 m/s Doppler resolution. A 9.658 m × 20 km/h window is cut around each
camera-labelled cyclist, resampled to 11 × 61, and written as a normal AEGIS
frame. Because the cyclist is often outside 9.66 m, every frame carries the
window origin in a sibling `offsets.json`; the dashboard shifts the range axis
and the reported range by that offset.

### Truck adaptation

Truck frames use the same VIDETEC-2 sensor, window, zero-notch interpolation,
and percentile power mapping as the cyclist class. Camera track classes 5
(semi-trailer, ~16 m) and 6 (truck or bus, ~11.5 m) are associated into passes
with a nearest-neighbour gate, and each pass becomes one recording. Because a
heavy vehicle is longer than the 9.658 m window, the chip holds the mid-body
return plus the trailer or bus edges rather than the whole silhouette; the
window origin is stored per frame for range reporting. Passes are thinned to
at least 350 ms spacing to match the nominal AEGIS cadence.

### Bird adaptation

The St Andrews release stores 64-chirp × 512-sample CPI cubes at 24 GHz
(λ = 12.49 mm, 0.6 m range resolution, 0.2 ms PRI). Each CPI is range-compressed
with per-chirp mean removal and a Hann-windowed FFT, then Doppler-compressed
across the 64 chirps. The bird track is separated from fixed site clutter by
subtracting a median-filtered background over range and requiring moving-target
prominence, after which a 9.658 m × 20 km/h window is centred on the detected
target. Every 31st CPI is kept (~397 ms cadence), and power is mapped with the
same −125 dBm / −85 dBm percentile convention. The source is real-valued, so
the Doppler sign is ambiguous; the importer uses the positive-velocity half and
records this limitation in `PROVENANCE.json`. The corpus is deliberately small
(6 recordings, 94 frames) and is reported as such.

The source maps have a zeroed Doppler notch around 0 km/h, which is linearly
interpolated before resampling. Power units in the archive are uncalibrated, so
each chip is referenced to −125 dBm at its 20th percentile and −85 dBm at its
99th percentile. This keeps relative dynamics while matching the RAD-DAR
absolute-power channel. It is a documented domain adaptation, not a claim of
absolute calibration, and the cyclist corpus is much smaller than RAD-DAR.

Recordings are split by **session group**, not by random frame. This prevents
paired captures such as `15-55a` / `15-55m`, or the two sensors that observed the
same cyclist pass, from appearing in both training and test sets.

## Architecture

```text
Browser (Jinja + Plotly)
        │  JWT + X-Session-ID
        ▼
FastAPI  ──►  per-session playback  ──►  3-frame causal window
   │                                        │
   │                                        ▼
   │                              normalization + ONNX model
   │                                        │
   ├── SQLite scan history ◄────────────────┤
   ├── PDF report (ReportLab)               │
   └── telemetry (range, velocity, SNR) ◄───┘
```

### Backend

- FastAPI with JWT-enforced routes and per-user/per-tab playback sessions
- ONNX Runtime inference with CUDA → CPU fallback
- SQLite with WAL mode, throttled scan logging, and automatic schema migration
- PDF reports containing probabilities, telemetry, and the range–Doppler map
- Upload validation for shape, finite values, dBm range, and constant frames

### Frontend

- Operational dark dashboard with range–Doppler heatmap and profile cuts
- Scenario playback, blind signal mode, mixed 6-class flow, evaluation mode, CSV upload
- Live telemetry, class probabilities, threat/abstain state, and event log
- Scan history, analyst feedback, analytics, and authenticated PDF download

### ML pipeline

- Reusable numpy data layer shared by training and inference
- On-disk frame cache, session-group split, class weighting, label smoothing
- Physics-aware augmentation: power offset, receiver noise, Doppler/range shift,
  and occasional frame fading
- Temperature scaling and a validation-derived abstention threshold
- Single-frame vs 3-frame comparison, ONNX export, parity check, and benchmark

## Repository layout

```text
app/
  api/endpoints/       auth, health, radar routes
  core/                settings and JWT/bcrypt security
  crud/                scan history and analytics queries
  db/                  SQLite session, bootstrap, migration
  models/              users and scan records
  schemas/             Pydantic response models
  services/            data, playback, inference, reports
ml/
  data.py              cached dataset loader
  torch_data.py        causal window dataset
  model.py             compact CNN
  train.py             training, calibration, evaluation
  export_onnx.py       ONNX export, parity, benchmark
ai_models/             deployed ONNX model + metadata
artifacts/             generated splits and evaluation reports
templates/             landing, login, dashboard
static/                JS, CSS, images
tests/                 pytest unit and API tests
docs/                  screenshots
```

## Quick start

### 1. Requirements

- Python 3.12
- Windows or Linux
- Optional NVIDIA GPU with a working CUDA 12 runtime for the fastest path

### 2. Install runtime dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at minimum:

```dotenv
AEGIS_ADMIN_USERNAME=admin
AEGIS_ADMIN_PASSWORD=change-me
```

The dataset archive `data_lake.zip` is extracted automatically on first startup
when no CSVs are present. The SQLite database is created at `runtime/aegis.db`.

### 4. Run

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/login`.

API documentation: `http://127.0.0.1:8000/docs`

### Local defaults

With no `.env`, development mode uses `admin` / `aegis-demo-2026` and shows the
credentials on the login page. This fallback is disabled when
`AEGIS_ENVIRONMENT=production`.

## Configuration

All settings use the `AEGIS_` prefix and can be set in `.env`.

| Setting | Default | Purpose |
|---|---|---|
| `AEGIS_ENVIRONMENT` | `development` | `production` enables strict password requirements and HSTS |
| `AEGIS_ADMIN_USERNAME` | `admin` | Bootstrap administrator |
| `AEGIS_ADMIN_PASSWORD` | demo fallback | Required in production |
| `AEGIS_RESET_ADMIN_PASSWORD` | `false` | Re-hash the admin password on startup |
| `AEGIS_DB_PATH` | `runtime/aegis.db` | SQLite location |
| `AEGIS_MODEL_PATH` | `ai_models/aegis-rd-v2-3f.onnx` | Deployed model |
| `AEGIS_MODEL_PROVIDER` | `auto` | `auto`, `cuda`, or `cpu` |
| `AEGIS_SCAN_INTERVAL_MS` | `400` | Client playback cadence |
| `AEGIS_LOG_INTERVAL_SECONDS` | `1.0` | Database write throttle |
| `AEGIS_MAX_UPLOAD_BYTES` | `2000000` | CSV upload limit |

## Using the dashboard

1. Sign in.
2. Pick **Drone**, **Human**, or **Car**, or load a **blind signal**.
3. Press **Start scan**.
4. Watch the range–Doppler map, class probabilities, telemetry, and event log.
5. Use **Eval mode** to reveal the ground-truth recording label and compute
   live correctness.
6. Open **History** to review logged scans, submit analyst feedback, or download
   a PDF report.
7. Open **Analytics** for effective class distribution, threat counts, timeline,
   and model metrics.

Uploaded CSVs must be an 11 × 61 numeric matrix (or its transpose) with finite
dBm values and at least 0.1 dB of variation.

### Mixed 6-class flow

The **SCENARIO SIMULATION** panel includes a **MIXED 6-CLASS FLOW** toggle, off by
default (`OFF · SINGLE RECORDING`). Turning it on builds a long continuous stream
that simulates realistic mixed traffic across all six classes:

- One random recording is selected per class (car, truck, cyclist, human, drone,
  bird). Shuffled contiguous windows of 6–14 frames are stitched per segment,
  classes alternate at segment boundaries, and segments are concatenated until
  roughly 1,500 frames (~10 minutes at the 400 ms cadence).
- The mixed stream is assembled **in memory only**. No files are written to
  `data_lake`, and the dataset counts remain 110 recordings / 19,854 frames.
- The session reports `scenario_class: "mixed"` and a `segment_count`; each frame
  carries its own per-frame label and per-source range offsets. Loading a
  scenario, random recording, or upload clears the toggle.
- In the UI, enabling the toggle stops any active scan, loads the stream (showing
  `STITCHING 6-CLASS FLOW…`), displays `LIVE · N SEGMENTS`, logs frame and segment
  counts, and auto-starts scanning. As scanning advances, the target class
  changes with each segment. Halting shows `PAUSED · N SEGMENTS`.
- With evaluation mode enabled, ground truth is read from the per-frame label
  (`session.ground_truth(frame_index)`), so **MATCH/MISS** and **EVAL ACCURACY**
  are scored for every mixed segment. Outside evaluation mode the truth stays
  hidden, and the 3-frame sequence window is clamped to the current segment so it
  never mixes two classes at a boundary.
- A mixed stream is finite (`loop: false`). At the last frame the scan returns
  `409 Playback complete at frame N/N`; the console shows `COMPLETE` and the
  cursor can be reset to replay or another scenario loaded.
- Turning the toggle off stops scanning and clears the mixed session server-side
  (`POST /api/v1/radar/session/clear`). Scanning is refused until a scenario or
  upload is loaded again.

The backend routes are `POST /api/v1/radar/load-mixed` and
`POST /api/v1/radar/session/clear` (bearer token and session header required),
backed by `SessionStore.load_mixed` / `assemble_mixed_stream` and
`SessionStore.delete`. Slow CSV loads for uncached recordings happen outside the
store lock. Blind random sessions also keep `scenario_class` hidden in
`GET /api/v1/radar/session` until evaluation mode is enabled.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/auth/token` | OAuth2 password login |
| `GET` | `/api/v1/auth/me` | Current user |
| `GET` | `/api/v1/health` | Public health/model status |
| `POST` | `/api/v1/radar/load-scenario/{class}` | Load a labelled recording |
| `POST` | `/api/v1/radar/load-random` | Load a blind recording |
| `POST` | `/api/v1/radar/load-mixed` | Load an in-memory mixed 6-class stream |
| `POST` | `/api/v1/radar/session/clear` | Clear the active playback session |
| `POST` | `/api/v1/radar/upload` | Validate and load a CSV frame |
| `GET` | `/api/v1/radar/scan` | Advance one frame and classify |
| `GET` | `/api/v1/radar/session` | Session state |
| `POST` | `/api/v1/radar/eval-mode` | Toggle ground-truth reveal |
| `POST` | `/api/v1/radar/reset` | Rewind the current recording |
| `GET` | `/api/v1/radar/history` | Paginated scan history |
| `GET` | `/api/v1/radar/report/{id}` | PDF report |
| `PUT` | `/api/v1/radar/feedback` | Analyst correction |
| `GET` | `/api/v1/radar/stats` | Aggregate analytics |
| `GET` | `/api/v1/radar/model` | Model metadata |
| `GET` | `/api/v1/radar/recordings` | Dataset catalog |

All radar routes require a bearer token and accept an `X-Session-ID` header to
isolate playback state between tabs or users.

## Training and evaluation

Install the training stack:

```powershell
pip install -r requirements-train.txt
```

Train a single-frame and a 3-frame model:

```powershell
python -m ml.train --sequence 1
python -m ml.train --sequence 3
```

Outputs:

- `ai_models/aegis-rd-v2-{1f,3f}.pt`
- `ai_models/aegis-rd-v2-{1f,3f}_metadata.json`
- `artifacts/splits/recording_split.json`
- `artifacts/eval/` metrics, confusion matrices, curves, and predictions

Export the selected model:

```powershell
python -m ml.export_onnx --sequence 3
```

The export performs a PyTorch/ONNX parity check and benchmarks CPU and CUDA
throughput, then writes the ONNX details back into the metadata.

### Measured results

Session-group split: 79 train / 15 validation / 16 test recordings,
14,510 / 2,482 / 2,862 frames.

| Model | Accuracy | Macro F1 | Accepted accuracy | Coverage |
|---|---:|---:|---:|---:|
| 1-frame | 90.46% | 0.8315 | 94.07% | 91.9% |
| **3-frame** | **94.93%** | **0.9131** | **96.82%** | **94.5%** |

The single-frame model loses most on `bird` (precision 0.427), `cyclist`
(precision 0.716), and `truck` (recall 0.801) — exactly the classes whose
signatures are range-extended or thin. Three frames of context recover much of
that: the deployed model uses the 3-frame window.

Per-class held-out performance for the 3-frame model:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Car | 0.985 | 0.907 | 0.944 |
| Truck | 0.877 | 0.979 | 0.925 |
| Cyclist | 0.949 | 0.768 | 0.849 |
| Human | 0.998 | 0.994 | 0.996 |
| Drone | 0.857 | 0.971 | 0.911 |
| Bird | 0.744 | 1.000 | 0.853 |

The main residual errors are car frames predicted as drone (66 of 804 car
frames) and cyclist frames predicted as truck (45 of 194). Both classes share
range-extended returns, and the cyclist corpus is only two training recordings
(205 frames). Bird recall is 1.000 on 32 test frames but precision is 0.744
(10 false birds among car, human, and drone frames), which is expected from a
94-frame corpus. Test support is thin for cyclist (194 frames) and bird (32
frames); those numbers are encouraging but not precise.

### ONNX benchmark

| Provider | Batch | Median latency | Throughput |
|---|---:|---:|---:|
| CPU | 1 | 0.381 ms | 2,624/s |
| CPU | 32 | 9.328 ms | 3,431/s |
| CUDA | 1 | 1.117 ms | 895/s |
| CUDA | 32 | 1.016 ms | 31,485/s |

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The suite covers dataset discovery, upload validation, leakage-free splitting,
telemetry, preprocessing, authentication, authorization, scenario and mixed-flow
playback, scan responses, upload handling, feedback, reports, session isolation,
and stats. The mixed flow and blind-session privacy are covered by
`tests/test_api.py::test_mixed_flow_streams_labeled_six_class_frames` and
`tests/test_api.py::test_random_scenario_is_blind_outside_eval`.

## Docker

```powershell
docker build -t aegis-radar .
docker run --rm -p 7860:7860 `
  -e AEGIS_ADMIN_PASSWORD=change-me `
  aegis-radar
```

The image runs as a non-root user on CPU-only ONNX Runtime. For a GPU host,
install `onnxruntime-gpu` and expose the NVIDIA container runtime.

### Hugging Face Spaces

This repository keeps the Space front matter at the top of this README. To deploy:

1. Set the Space secret `AEGIS_ADMIN_PASSWORD`.
2. Keep `AEGIS_ENVIRONMENT=production`.
3. Build with the included Dockerfile on port `7860`.
4. Expect CPU inference on the free tier; the model is small enough for it.

## Security notes

- JWT is validated on every protected route, not only hidden in the UI.
- Passwords are bcrypt-hashed; tokens expire after 8 hours by default.
- Production refuses to start without `AEGIS_ADMIN_PASSWORD`.
- Uploads are size, encoding, shape, finiteness, range, and variance checked.
- Output is rendered with `textContent`, and a restrictive CSP is applied.
- Scan writes are throttled; playback state is isolated per session.

## Limitations

- Six classes: car, truck, cyclist, human, drone, bird. There is no explicit
  clutter or unknown-entity class; bird and cyclist corpora are small, and bird
  chips come from a different 24 GHz sensor with ambiguous Doppler sign.
- The dataset is recorded, not live; playback timing is simulated.
- Absolute range/velocity values are approximations from published geometry.
- No CFAR detection, tracking filter, or multi-target association.
- Free-tier deployment uses CPU; the laptop CUDA path is the fast demo path.
- The legacy ResNet50V2 H5 model is retained only for historical comparison and
  is not used by the runtime.

## Research directions

- Sequence-aware range–Doppler classification with causal windows
- Session-group evaluation to expose cross-recording generalization
- Calibrated abstention for unknown or low-quality inputs
- Car-vs-drone confusion analysis using Doppler spread and range extent
- Cross-dataset transfer and additional public radar classes
- Explainability with occlusion or gradient-based range–Doppler attribution

## Acknowledgements

Dataset: RAD-DAR / RDRD range–Doppler database. The project is an academic
prototype and is not certified for operational threat assessment.
