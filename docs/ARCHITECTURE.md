# MicroTrack Vision — System Architecture & Design

## 1. Pipeline & System Architecture

```mermaid
flowchart LR
    A["Input Video (.mp4/.webm/.mov)"] --> B["Ingest & Normalization<br/>(Decode, Validate, 1280x720 Letterbox, 10 FPS)"]
    B --> C["Detector Adapter<br/>(YOLO11n / YOLO26n / YOLO26s, Predict-Only)"]
    C --> D["Adaptive Vision Tiler<br/>(Full-frame + Overlapping Tiles + Uncertain Regions)"]
    D --> E["Coordinate Restoration & Class-Aware NMS"]
    E --> F["Scene-Relative Motion<br/>(RANSAC Static-Feature Affine Fit)"]
    F --> G["Custom Kalman Predict & Cost Matrix<br/>(IoU + Mahalanobis + Scale/Dir + Class + Gating)"]
    G --> H["Identity Decision Buffer<br/>(2-3 Frame Look-Ahead for Near-Ties)"]
    H --> I["Lifecycle, Occlusion Memory & Negative Evidence"]
    I --> J["Smart Stationary Rejection<br/>(Sustained Displacement + Hysteresis)"]
    J --> K["Annotated MP4 Renderer<br/>(H.264 via imageio-ffmpeg)"]
    J --> L["Telemetry & Provenance<br/>(SQLite + Arrow/Parquet + Polars)"]
    L --> M["FastAPI + React Console<br/>(Playback, Passport, Heatmaps, Inspector)"]
```

## 2. Identity & Motion State Machines

### Identity Lifecycle
```mermaid
stateDiagram-v2
    [*] --> TENTATIVE: New compatible detection
    TENTATIVE --> CONFIRMED: >=3 compatible obs + motion evidence
    TENTATIVE --> TERMINATED: Weak/unconfirmed timeout
    CONFIRMED --> LOST: Missed observation (Occlusion Memory)
    LOST --> RECOVERED: Gated re-acquisition within buffer
    RECOVERED --> CONFIRMED: Next compatible observation
    LOST --> TERMINATED: Negative Evidence / Exit / Buffer expiry
    CONFIRMED --> TERMINATED: Exited FOV
```

### Motion State Machine
```mermaid
stateDiagram-v2
    [*] --> UNKNOWN: Track created
    UNKNOWN --> MOVING: Sustained size-normalized displacement
    UNKNOWN --> STATIONARY: Window elapsed with residual < threshold
    MOVING --> TEMP_STOPPED: Velocity drops below hysteresis low
    TEMP_STOPPED --> MOVING: Displacement resumes (same ID)
    TEMP_STOPPED --> STATIONARY: Stop exceeds stationary window
    STATIONARY --> MOVING: Significant sustained displacement (resumes ID if eligible)
```

## 3. Data Storage ER Diagram (Hybrid SQLite + Apache Arrow/Parquet)

```mermaid
erDiagram
    RUNS ||--o{ FRAME_METRICS : has
    RUNS ||--o{ TRACKS : contains
    RUNS ||--o{ DETECTIONS : produces
    RUNS ||--o{ TRACK_EVENTS : logs
    RUNS ||--o{ INFERENCE_REGIONS : records
    RUNS ||--o{ EVALUATION : scores
    TRACKS ||--o{ TRACK_EVENTS : emits

    RUNS {
        string run_id PK
        string status
        string source_path
        string source_sha256
        string config_sha256
        string weights_sha256
        string device
        int total_frames
        float achieved_fps
        string created_at
        string completed_at
    }
    DETECTIONS {
        string run_id
        int frame_idx
        int det_idx
        string class_name
        float conf
        float x1
        float y1
        float x2
        float y2
        string source_pass
    }
    TRACKS {
        string run_id
        int track_id
        string class_name
        string identity_state
        string motion_state
        boolean is_public
        int first_frame
        int last_frame
        float health_score
    }
    TRACK_EVENTS {
        string run_id
        int frame_idx
        int track_id
        string event_type
        string reason
        float cost
        string provenance
    }
```

- **SQLite (`microtrack.db`)**: Transactional run/job metadata, schema migrations, configuration hashes, status transitions, and artifact paths.
- **Apache Arrow / Parquet (`data/runs/<run_id>/telemetry/*.parquet`)**: Columnar storage for `detections`, `tracks_history`, `track_events`, `frame_metrics`, `inference_regions`, and `evaluation`, queried lazily via **Polars**.

## 4. Threat Model & Security Controls

| Threat | Mitigation |
| :--- | :--- |
| Arbitrary file upload / disguised binary | Validate uploaded video by real OpenCV/FFmpeg decode (not extension); enforce size (`500 MB`) and duration (`300 s`) limits. |
| Path traversal / unsafe filenames | Server-generated UUID `run_id`; sanitize filenames; resolve and assert all paths stay within configured `MICROTRACK_DATA_DIR`. |
| Shell injection | Subprocess calls (e.g. FFmpeg) use argument arrays (`shell=False`) with explicit timeouts and cleanup. |
| Unsafe weight deserialization | Never accept arbitrary uploaded `.pt` files; only load vetted Ultralytics weights verified against known SHA-256 checksums. |
| SSRF | No arbitrary URL fetching in upload/API endpoints. |
| Resource exhaustion (DoS) | Bounded job queue (single active heavy inference worker on local hardware), bounded frame queues, explicit cancellation. |
| Cross-origin abuse | Explicit CORS allowlist (`127.0.0.1:5173`, `localhost:5173`), localhost bind default. |

## 5. Architecture Decision Records (ADRs)

- **ADR-001: Custom 8-State Kalman Filter + Linear Assignment (`scipy.optimize.linear_sum_assignment`)**: Required by assignment (no ByteTrack/SORT/Norfair/YOLO-track). State `[cx, cy, w, h, vx, vy, vw, vh]` with actual `dt = 0.1s` (10 FPS), Joseph-form covariance update for numerical stability, Mahalanobis + IoU + scale/direction + class cost matrix, and explicit dummy unmatched rows/columns so infeasible matches are never forced.
- **ADR-002: Hybrid SQLite + Arrow/Parquet + Polars**: SQLite handles transactional job state and migrations; Arrow/Parquet handles high-volume per-frame telemetry with ZSTD compression and Polars lazy scans without requiring external database servers.
- **ADR-003: Dual State Machine (Identity vs Motion)**: Decouples track existence (`TENTATIVE/CONFIRMED/LOST/RECOVERED/TERMINATED`) from kinematic motion (`UNKNOWN/MOVING/TEMP_STOPPED/STATIONARY`), ensuring parked vehicles never pollute public moving IDs while temporarily stopped vehicles in traffic retain their internal ID.
- **ADR-004: `imageio-ffmpeg` for H.264 MP4 Output**: System `ffmpeg` is absent on host; `imageio-ffmpeg` bundles a verified FFmpeg binary so annotated MP4s are browser-playable H.264 (`libx264` + `yuv420p` + `faststart`) rather than OpenCV `mp4v` which fails in Chrome/Safari.

## 6. Requirements-to-Test Matrix

| Requirement | Module | Test File |
| :--- | :--- | :--- |
| 1280×720 @ 10 FPS normalization, letterbox, no fake frames | `video/ingest.py` | `tests/test_video_ingest.py` |
| Custom KF 8-state, Joseph update, positive dims | `tracker/kalman.py` | `tests/test_kalman.py` |
| Cost matrix, gating, dummy unmatched, ties | `tracker/association.py` | `tests/test_association.py` |
| Occlusion Memory (P0) & Stationary Rejection (P0) | `tracker/lifecycle.py`, `motion_state.py` | `tests/test_tracker_lifecycle.py` |
| Automated Fault Injection (P0) | `eval/fault_injection.py` | `tests/test_fault_injection.py` |
| Adaptive Tiling (P1), Temporal Accumulator (P1), Decision Buffer (P1) | `detector/tiling.py`, `tracker/evidence.py` | `tests/test_innovations.py` |
| Selective Time-Rewind Recovery (P2) | `tracker/rewind.py` | `tests/test_rewind.py` |
| SQLite + Arrow/Parquet + Polars integrity | `telemetry/storage.py` | `tests/test_telemetry.py` |
| FastAPI endpoints, upload security, cancellation | `api/routes.py`, `worker.py` | `tests/test_api.py` |
