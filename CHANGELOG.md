# Changelog

## v0.1.0 (2026-12-15)
- Initial release of MicroTrack Vision end-to-end pipeline, standalone CLI, FastAPI backend, and React telemetry console.
- Implemented custom 8-state NumPy Kalman Filter (Joseph covariance update), weighted Hungarian association with dummy unmatched nodes, Occlusion Memory (P0), Smart Stationary Rejection (P0), and Automated Fault Injection (P0).
- Implemented Adaptive Vision Tiling (P1), Motion Passport (P1), Explainable Inspector (P1), Blind-spot Heatmaps (P1), Temporal Evidence Accumulator (P1), Identity Decision Buffer (P1), Scene-Relative Motion (P1), Negative Evidence (P1), Track Health Monitor (P1), Computational Budget Controller (P1), Self-Auditing Provenance (P1), and Selective Time-Rewind Recovery (P2).
- Added SQLite + Apache Arrow/Parquet + Polars storage layer and multi-stage CPU Docker configuration.
