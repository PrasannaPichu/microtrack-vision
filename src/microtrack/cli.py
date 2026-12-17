"""Standalone Core CLI for MicroTrack Vision (independent of dashboard)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from microtrack.config import PipelineConfig
from microtrack.runner import execute_pipeline_run
from microtrack.telemetry.storage import RunMetadataStore
from microtrack.video.ingest import normalize_video_to_mp4, probe_video


def main() -> None:
    parser = argparse.ArgumentParser(prog="microtrack", description="MicroTrack Vision CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_norm = sub.add_parser("normalize", help="Normalize video to 1280x720 @ 10 FPS MP4")
    p_norm.add_argument("input", type=Path)
    p_norm.add_argument("output", type=Path)
    p_norm.add_argument("--max-frames", type=int, default=None)

    p_run = sub.add_parser("run", help="Run end-to-end detection, tracking, rendering, and telemetry")
    p_run.add_argument("input", type=Path)
    p_run.add_argument("--model", choices=["yolo11n", "yolo26n", "yolo26s"], default="yolo26s")
    p_run.add_argument("--mode", choices=["baseline", "fixed_tile", "adaptive"], default="adaptive")
    p_run.add_argument("--imgsz", type=int, default=960)
    p_run.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p_run.add_argument("--max-frames", type=int, default=None)
    p_run.add_argument("--debug-overlays", action="store_true")
    p_run.add_argument("--rewind", action="store_true", help="Enable offline P2 Selective Time-Rewind Recovery")
    p_run.add_argument("--run-id", type=str, default=None)

    p_probe = sub.add_parser("probe", help="Inspect video metadata and SHA-256")
    p_probe.add_argument("input", type=Path)

    args = parser.parse_args()

    if args.command == "probe":
        meta = probe_video(args.input)
        print(json.dumps({
            "path": str(meta.path),
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
            "duration_sec": round(meta.duration_sec, 3),
            "sha256": meta.sha256,
        }, indent=2))
    elif args.command == "normalize":
        meta = normalize_video_to_mp4(args.input, args.output, 1280, 720, 10.0, max_frames=args.max_frames)
        print(f"Normalized {meta.path}: {meta.width}x{meta.height} @ {meta.fps} FPS, {meta.frame_count} frames")
    elif args.command == "run":
        cfg = PipelineConfig()
        cfg.detector.model_name = args.model
        cfg.detector.input_size = args.imgsz
        cfg.detector.device = args.device
        cfg.tiling.mode = args.mode
        cfg.tracker.enable_rewind_recovery = args.rewind
        store = RunMetadataStore(cfg.data_dir / "microtrack.db")
        summary = execute_pipeline_run(
            source_video=args.input,
            cfg=cfg,
            run_id=args.run_id,
            max_frames=args.max_frames,
            show_debug_overlays=args.debug_overlays,
            store=store,
        )
        print(json.dumps({
            "run_id": summary.run_id,
            "status": summary.status,
            "total_frames": summary.total_frames,
            "achieved_fps": summary.achieved_fps,
            "wall_time_sec": summary.wall_time_sec,
            "device": summary.device,
            "det_p50_ms": summary.det_p50_ms,
            "det_p95_ms": summary.det_p95_ms,
            "trk_p50_ms": summary.trk_p50_ms,
            "trk_p95_ms": summary.trk_p95_ms,
            "public_track_count": summary.public_track_count,
            "stationary_suppressed_count": summary.stationary_suppressed_count,
            "output_video_path": str(summary.output_video_path),
            "telemetry_dir": str(summary.telemetry_dir),
        }, indent=2))


if __name__ == "__main__":
    main()
