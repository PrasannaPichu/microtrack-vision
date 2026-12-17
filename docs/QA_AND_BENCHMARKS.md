# QA Report, Benchmarks, and Scaling Guide

## 1. Detector Empirical Benchmark (30 Sampled Saigon 720p Frames, Apple MPS)

| Model | Input Size | Device | Total Dets | Tiny (<40×40) | Mean Conf | p50 (ms) | p95 (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n` | 640 | mps | 135 | 10 | 0.3310 | 8.47 | 18.14 | 51.79 |
| `yolo11n` | 960 | mps | 197 | 45 | 0.3552 | 10.80 | 15.80 | 59.76 |
| `yolo26n` | 640 | mps | 141 | 14 | 0.2879 | 8.41 | 11.43 | 104.09 |
| `yolo26n` | 960 | mps | 178 | 46 | 0.3332 | 10.98 | 12.11 | 85.43 |
| `yolo26s` | 640 | mps | 220 | 39 | 0.3507 | 12.87 | 15.03 | 60.47 |
| **`yolo26s`** | **960** | **mps** | **289** | **105** | **0.3530** | **19.11** | **21.05** | **44.25** |

## 2. Ablations A–E (60-Frame Saigon 720p/10fps Slice, `yolo26s @ 960`, MPS)

| Ablation | Mode | Achieved FPS | Det p50 (ms) | Det p95 (ms) | Trk p50 (ms) | Public Tracks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| A: Baseline Full-Frame | `baseline` | 34.39 | 19.92 | 22.36 | 0.64 | 20 |
| B: Fixed Overlap Tile | `fixed_tile` | 7.28 | 123.78 | 150.17 | 1.52 | 43 |
| C: Adaptive Vision | `adaptive` | 9.75 | 91.84 | 101.85 | 1.37 | 38 |
| D: Adaptive + Decision Buffer | `adaptive` | 9.68 | 92.15 | 106.20 | 1.38 | 37 |
| E: Full + Scene Motion + Rewind | `adaptive` | 6.78 | 92.80 | 103.49 | 9.01 | 34 |

## 3. Synthetic Labeled Benchmark (Crossing + Occlusion + Stationary + Exit)
- **Precision**: `1.0000` (195 TP, 0 FP)
- **Recall**: `0.9466` (195/206)
- **IDF1**: `0.9726`
- **HOTA-style proxy at IoU 0.50**: `0.9729`
- **ID Switches**: `0`
- **Stationary False Positives**: `0`
- **Tiny (<40×40) Recall**: `0.9466` (195/206)

The HOTA-style proxy is the square root of detection accuracy times the fraction of matched detections retained by global ID assignment. These results are synthetic and use the project evaluator. Tiny refers to box area below 1,600 square pixels.

## 4. Apache Arrow / Parquet & Polars Benchmark

| Rows | Write Time (ms) | Write Throughput (rows/s) | Disk Size (ZSTD) | Polars Filtered Agg p95 (ms) |
| :---: | :---: | :---: | :---: | :---: |
| 10,000 | 1.78 | 5,607,346 | 189.0 KB | 1.37 |
| 50,000 | 6.43 | 7,774,438 | 934.5 KB | 0.97 |
| 200,000 | 25.30 | 7,906,154 | 3,823.2 KB | 1.98 |

## 5. Production Scaling Path (Kafka / Flink / Iceberg)
For multi-camera city-scale deployments beyond single-video local execution:
- **Ingest**: RTSP/WebRTC edge decoders publish frame metadata + compressed crops to **Apache Kafka** partitioned by `camera_id` (preserving per-camera frame order).
- **Stream Processing**: **Apache Flink** stateful operators execute per-camera `MicroTrackerEngine` keyed by `camera_id` with RocksDB state backend and event-time watermarks.
- **Lakehouse**: Telemetry streams sink into **Apache Iceberg** tables backed by Parquet on S3/GCS, enabling time-travel queries and cross-intersection aggregate analytics without single-node SQLite contention.
