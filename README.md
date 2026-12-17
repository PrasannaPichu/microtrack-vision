# MicroTrack Vision

MicroTrack Vision detects and tracks **small moving bicycles and motorcycles** in traffic video. The current console supports file upload, tracking, synchronized source and annotated playback, frame inspection, Motion Passports, diagnostic heatmaps, and telemetry export. It runs locally with a React and TypeScript frontend, FastAPI, SQLite run metadata, and Apache Arrow/Parquet telemetry queried with Polars.

## Run it locally

From the repository root, with Python 3.12 and Node.js installed:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python scripts/download_assets.py
.venv/bin/microtrack normalize data/raw/Saigon_traffic-oVbn3HeLDA0.webm data/normalized/saigon_720p_10fps.mp4
(cd frontend && npm ci && npm run build)
.venv/bin/uvicorn microtrack.api.app:app --host 127.0.0.1 --port 8001
```

Open [the local console](http://127.0.0.1:8001). Choose the preset and launch tracking, or select a video to upload and process. For headless operation:

```bash
.venv/bin/microtrack run data/normalized/saigon_720p_10fps.mp4 --model yolo26s --mode adaptive
.venv/bin/python -m pytest
```

The download script fetches the attributed sample and detector weights. Input footage, generated MP4s, weights, and runtime databases are local artifacts. The CLI prints the output location. Native macOS supports Apple MPS when available. CPU is the fallback.

## Detection and custom tracking

The take-home input is **1280×720 at 10 FPS** and at least **30 seconds** long. The normalized Saigon sample is **468 frames (46.8 seconds)**. A small target is a box below **1,600 px²**, an area threshold around 40×40 pixels. Movement is based on sustained displacement with scale-aware thresholds and a separate stopped state. The annotated output shows observed moving tracks by default.

The detector uses pretrained YOLO in predict mode. The tracker implements its own NumPy Kalman motion model, weighted association (IoU, gated position, direction, scale and class compatibility), and identity lifecycle. SciPy solves the one-to-one assignment including unmatched options. Candidate promotion requires repeated observations and motion evidence. Confirmed tracks can retain identity through short detection gaps. Stationary candidates do not receive a public moving ID.

## Project innovations

| Area | Implemented mechanisms and review tools |
| --- | --- |
| Tiny-object detection | **Adaptive Vision** compares full-frame and overlapping tile inference. The **Compute Budget Controller** bounds additional tile work. **Temporal Evidence Accumulation** evaluates weak candidates across frames. |
| Identity handling | **Occlusion Memory**, **Identity Decision Buffer**, **Negative Evidence**, and **Track Health** inform recovery and ambiguous associations. **Selective Time-Rewind** is an optional offline recovery experiment. |
| Motion filtering | **Smart Stationary Rejection** and **Scene-Relative Motion** address detector jitter, temporary stops, and camera movement. |
| Explainability | **Motion Passport**, **Tracking Inspector**, **Blind-Spot Heatmaps**, and **Track Provenance** expose tracker signals and decisions. |
| Verification | **Automated Fault Injection** exercises controlled crossing, occlusion, jitter, and other failure scenarios. |

## Results and limitations

The documented updated Saigon run achieved **8.83 processing FPS** on Apple Silicon with PyTorch MPS. It emitted **192 public track IDs**, of which **95** had three or fewer observed moving frames, and reported **12 stationary suppressions**. The run-specific report records the hardware and timings. The ID count is a tracker output and has no physical count ground truth. Synthetic accuracy results and the HOTA-style proxy are reported separately.

Dense overlaps, very small scooters, camera movement, and short tracks remain challenging. The next experiments are a fixed-camera test with manually checked identities, a dedicated parked-vehicle case, and batched tile inference measured against small-object detection quality. See [QA and benchmarks](docs/QA_AND_BENCHMARKS.md), [release measurements](docs/RELEASE_REVIEW.md), [architecture](docs/ARCHITECTURE.md), and [deployment notes](docs/STORAGE_AND_DEPLOYMENT.md).

Source footage: [Saigon traffic by Karel Bilek](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm), CC BY-SA 4.0. Normalization resizes/resamples the footage and annotations add tracker overlays. See [third-party notices](LICENSE_NOTICES.md) for dependency and model terms.

The [CI workflow example](docs/github-actions-ci.example.yml) records the backend and frontend checks. To enable it on GitHub, copy it to `.github/workflows/ci.yml` using a credential authorized to manage Actions workflows.
