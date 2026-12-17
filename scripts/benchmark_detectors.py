"""Empirical detector comparison (yolo11n, yolo26n, yolo26s) on Saigon 720p/10fps sample frames."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from microtrack.detector.yolo_adapter import YoloDetectorAdapter


def main() -> None:
    video_path = Path("data/normalized/saigon_720p_10fps.mp4")
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    idx = 0
    while len(frames) < 30:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 10 == 0:  # sample 1 frame per second across 30s
            frames.append(frame)
        idx += 1
    cap.release()

    models = ["yolo11n", "yolo26n", "yolo26s"]
    results = []

    for model_name in models:
        for imgsz in [640, 960]:
            adapter = YoloDetectorAdapter(
                model_name=model_name,
                weights_dir=Path("weights"),
                device="auto",
                target_class_ids=[1, 3],
            )
            adapter.warmup(imgsz=imgsz)

            latencies = []
            total_dets = 0
            tiny_dets = 0
            confs = []

            for f in frames:
                t0 = time.perf_counter()
                dets = adapter.detect(f, conf_thresh=0.15, imgsz=imgsz)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                total_dets += len(dets)
                for d in dets:
                    if d.is_tiny(1600.0):
                        tiny_dets += 1
                    confs.append(d.confidence)

            p50 = float(np.percentile(latencies, 50))
            p95 = float(np.percentile(latencies, 95))
            fps = 1000.0 / float(np.mean(latencies))
            row = {
                "model": model_name,
                "imgsz": imgsz,
                "device": adapter.device_used,
                "frames": len(frames),
                "total_dets": total_dets,
                "tiny_dets_lt_40x40": tiny_dets,
                "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "fps": round(fps, 2),
            }
            results.append(row)
            print(json.dumps(row))

    Path("data/detector_benchmark.json").write_text(json.dumps(results, indent=2))
    print("Saved data/detector_benchmark.json")


if __name__ == "__main__":
    main()
