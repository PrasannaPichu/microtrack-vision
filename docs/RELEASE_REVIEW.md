# MicroTrack Vision — Release Review & QA Report

## 1. Summary & Commit
- **Working Branch**: `main` (reconciled from `6ba8068` + `MicroTrack_Vision_Release_Candidate.zip`)
- **Hardware**: Apple Silicon ARM64 (macOS, 24 GB RAM, Python 3.12.14, PyTorch 2.15.0 MPS)
- **Default Annotated Video Policy**: Displays currently observed moving tracks only (`missed_frames == 0` and `motion_state == MOVING`). Predicted-only (`[PRED]`), stationary, and tentative tracks remain available in debug overlays and telemetry.

## 2. Real-Video Tracking Findings (`saigon_720p_10fps.mp4`, 1280×720, 10 FPS, 468 frames / 46.8s)
| Metric | Previous Candidate (`saigon_release_review`) | Updated Release (`saigon_release_v2`) |
| :--- | :--- | :--- |
| Public Track IDs | 282 | **192** (-31.9%) |
| Public IDs with ≤ 3 observed moving frames | 169 / 282 (59.9%) | **95 / 192 (49.5%)** |
| Median observed moving frames / public ID | 3.0 | **4.0** |
| Stationary Suppressions | 0 | **12** (18 suppression events, 129 stationary frames) |
| Throughput (`yolo26s`, adaptive, MPS) | 8.03 FPS (CPU) / 8.75 FPS (MPS) | **8.83 FPS** (`52.98s` wall, det p50 `100.82 ms`, trk p50 `8.41 ms`) |
| Annotated MP4 Decode Check | 468/468 frames | **468/468 frames** (1280×720, 10.0 FPS) |

### Root Causes Fixed
1. **Premature Public Promotion**: Raised `confirm_obs` from `3` to `4` and gated public promotion on `moving_frames >= 2`, eliminating 1-frame post-promotion noisy flashes.
2. **Kalman Scale-Collapse Jumps**: Added a hard symmetric log-ratio gate (`dw <= 0.85`, `dh <= 0.85`) in `association.py` so foreground bikes cannot steal distant tiny detections.
3. **Occlusion Gap Retention**: Raised `occlusion_buffer` from `10` to `15` frames and `negative_evidence` termination threshold from `1.25` to `1.60` for confirmed/recovered tracks.
4. **Stationary Suppression**: Removed the `win >= 3` `smoothed_speed >= 3.0` shortcut in `MotionTracker` that promoted jittering stopped bikes to `MOVING`, enabling 12 stationary suppressions on the real clip.

## 3. Automated & Live Verification
- `ruff check src tests`: **PASS** (0 errors)
- `pytest -v`: **PASS** (13/13 passed in 0.90s)
- `cd frontend && npm run build`: **PASS** (`tsc -b && vite build` in 1.32s, `index-DeLv3UJA.js`, `index-Ctt7NX_3.css`)
- Live FastAPI HTTP checks (`http://127.0.0.1:8001`): **PASS** (`/`, `/api/v1/health`, `/api/v1/ready`, `/api/v1/videos/presets`, `/api/v1/runs`, `/api/v1/runs/saigon_release_v2`, `/metrics/frames`, `/tracks`, `/tracks/1/passport`, `/frames/150`, `/track-events`, `/heatmaps`, `/artifacts/telemetry/tracks.parquet`, and `206 Partial Content` byte-range streaming for both `source.mp4` and `annotated.mp4`)
- Docker build & container smoke test: **BLOCKED** (Docker daemon not running on host)
- Live Chrome DevTools / Inspo / Mobbin interactive browser QA: **BLOCKED** (`DevToolsActivePort` missing; Inspo/Mobbin not exercised without live browser session)

## 4. Known Limitations
- `saigon_720p_10fps.mp4` is a dense active intersection; while 12 stopped/slow bikes were suppressed, long-duration parked-bike validation would benefit from a dedicated curb-parking clip.
- HOTA-style proxy (`0.9729` at IoU 0.50) in `docs/QA_AND_BENCHMARKS.md` uses the synthetic project evaluator and is distinct from standardized HOTA on real-world ground truth.
