# MicroTrack Vision

MicroTrack Vision detects and tracks **small moving bicycles and motorcycles** in traffic video. The current console supports file upload, tracking, synchronized source and annotated playback, frame inspection, Motion Passports, diagnostic heatmaps, and telemetry export. It runs locally with a React and TypeScript frontend, FastAPI, SQLite run metadata, and Apache Arrow/Parquet telemetry queried with Polars.

![MicroTrack Vision console with synchronized original and annotated traffic footage](docs/media/synchronized-playback.webp)

## See the results

| Viewer | What to look for |
| --- | --- |
| [Frame Inspector](docs/media/frame-inspector.webp) | Which tiles ran, why they ran, and each track’s state and provenance in the selected frame. |
| [Blind-Spot Heatmaps](docs/media/blind-spot-heatmaps.webp) | Spatial estimates of moving density, uncertainty, occlusion, and extra inference. |
| [Telemetry Charts](docs/media/telemetry-charts.webp) | Detector and tracker latency against a 100 ms budget, plus detections and tiny-target counts. |
| [Motion Passports](docs/media/motion-passports.webp) | Track lifetimes, public IDs, motion states, and health. |

| Annotated demo | Encoded output |
| --- | --- |
| [46.8-second tracking run](https://github.com/PrasannaPichu/microtrack-vision/raw/refs/heads/main/docs/media/9feb2a377979_annotated.mp4) | 468 frames, 1280×720 at 10 FPS |
| [31-second custom-upload run](https://github.com/PrasannaPichu/microtrack-vision/raw/refs/heads/main/docs/media/35223c12ba8a_annotated.mp4) | 310 frames, 1280×720 at 10 FPS |

The 10 FPS figure is the playback rate of the exported files. Processing throughput depends on hardware, detector settings, and the footage.

## Run it locally

Install Python 3.12 and Node.js with npm. The first setup downloads Python and frontend dependencies, model weights, and a sample clip. From a terminal:

```bash
git clone https://github.com/PrasannaPichu/microtrack-vision.git
cd microtrack-vision
```

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps -e .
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

The download script fetches the attributed sample and detector weights. Downloaded footage, detector weights, and the application’s generated outputs remain local. The two published examples live in `docs/media/`. The CLI prints the output location. Native macOS supports Apple MPS when available. CPU is the fallback.

## Work through a run

1. Select the **Saigon 720p** preset or upload your own video. Choose a detector and select baseline, fixed tiling, or Adaptive Vision. For a quick smoke run, set **Max Frames** to 20.
2. Launch the run and follow its progress. Select it in **Run History** to reopen its results.
3. Use **Synchronized Playback** to compare original and annotated footage. Step through individual frames or open the **Frame Inspector** to see per-frame decisions.
4. Inspect spatial patterns in **Blind-Spot Heatmaps**, timing and detections in **Telemetry Charts**, and individual track histories in **Motion Passports**.
5. Download the annotated MP4 or the Parquet telemetry. Public track IDs identify tracks within a run.

## How the pieces connect

```mermaid
flowchart TD
    ui["React console or CLI"] --> video["Decode and normalize video"]
    video --> detect["YOLO prediction and adaptive tiling"]
    detect --> track["Custom tracker and motion filtering"]
    track --> result["MP4, SQLite run metadata, and Arrow/Parquet telemetry"]
```

FastAPI submits jobs and serves progress, video, and results to the console. Polars queries the per-frame columnar data used by the analysis views. See the [repository layout](docs/REPOSITORY_LAYOUT.md) for what a fresh clone contains.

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

## Development and verification

Development used iterative prompts to refine the tracker, diagnostics, and dashboard. The source, test suites, and benchmark reports record the resulting implementation and its measured behavior.

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src/microtrack
(cd frontend && npm run build)
```

The [CI workflow example](docs/github-actions-ci.example.yml) records the backend and frontend checks. To enable it on GitHub, copy it to `.github/workflows/ci.yml` using a credential authorized to manage Actions workflows.
