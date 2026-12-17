# Repository layout

| Path | Contents |
| --- | --- |
| `src/microtrack/` | CLI, FastAPI routes, video processing, detector adapter, tracker, storage, and analytics. |
| `frontend/` | React and TypeScript console, styles, bundled backdrop, and npm manifests. |
| `tests/` | Tests for tracking, API behavior, storage, and recording and export integration. |
| `scripts/` | Sample and model asset downloader, detector benchmarks, telemetry benchmarks, and ablations. |
| `data/*.json` | Asset manifest and published benchmark summaries. |
| `docs/` | Architecture, measurement reports, deployment notes, screenshots, and two annotated demo videos. |
| Root manifests and Docker files | Python dependency lock, environment template, and container build configuration. |

A fresh checkout regenerates its Python environment, npm dependencies, frontend bundle, sample assets, SQLite database, and outputs. Local uploads, run outputs, caches, model weights, patch files, and submission archives are excluded from source control. The five screenshots and the two annotated MP4s in `docs/media/` are documentation assets.
