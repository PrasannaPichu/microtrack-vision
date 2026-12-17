"""End-to-end single-video MicroTrack Vision pipeline runner."""

from __future__ import annotations

import json
import os
import platform
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from microtrack.config import PipelineConfig
from microtrack.detector.tiling import AdaptiveVisionRunner
from microtrack.detector.yolo_adapter import YoloDetectorAdapter
from microtrack.telemetry.storage import ParquetTelemetryWriter, RunMetadataStore
from microtrack.tracker.engine import MicroTrackerEngine
from microtrack.tracker.motion_state import MotionState
from microtrack.video.ingest import iter_normalized_frames, probe_video, sha256_file
from microtrack.video.render import AnnotatedVideoWriter


@dataclass(slots=True)
class RunSummary:
    run_id: str
    status: str
    total_frames: int
    achieved_fps: float
    wall_time_sec: float
    device: str
    det_p50_ms: float
    det_p95_ms: float
    trk_p50_ms: float
    trk_p95_ms: float
    output_video_path: Path
    telemetry_dir: Path
    public_track_count: int
    stationary_suppressed_count: int


def collect_hardware_info(device: str) -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "cpu_count": os.cpu_count(),
    }


def execute_pipeline_run(
    source_video: Path,
    cfg: PipelineConfig,
    run_id: str | None = None,
    max_frames: int | None = None,
    show_debug_overlays: bool = False,
    store: RunMetadataStore | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> RunSummary:
    """Execute full detection, custom tracking, rendering, and telemetry persistence."""
    rid = run_id or uuid.uuid4().hex[:12]
    meta = probe_video(source_video)
    est_frames = int(round(meta.duration_sec * cfg.video.target_fps))
    if max_frames is not None:
        est_frames = min(est_frames, max_frames)
    est_frames = max(1, est_frames)

    run_dir = cfg.data_dir / "runs" / rid
    telemetry_dir = run_dir / "telemetry"
    output_video = run_dir / f"{rid}_annotated.mp4"
    run_dir.mkdir(parents=True, exist_ok=True)

    adapter = YoloDetectorAdapter(
        model_name=cfg.detector.model_name,
        weights_dir=cfg.weights_dir,
        device=cfg.detector.device,
        target_class_ids=cfg.detector.target_class_ids,
    )
    adapter.warmup(imgsz=cfg.detector.input_size)
    hw_info = collect_hardware_info(adapter.device_used)

    if store is not None and store.get_run(rid) is None:
        store.create_run(
            run_id=rid,
            source_filename=source_video.name,
            source_path=str(source_video),
            source_sha256=meta.sha256,
            config_json=json.dumps(cfg.model_dump(mode="json")),
            config_sha256=cfg.config_hash(),
            weights_sha256=adapter.weights_sha256,
            device=adapter.device_used,
            hardware_info=hw_info,
            total_frames=est_frames,
            telemetry_dir=str(telemetry_dir),
        )

    if store is not None:
        store.update_progress(rid, "running", 0, est_frames)

    vision = AdaptiveVisionRunner(cfg.detector, cfg.tiling)
    engine = MicroTrackerEngine(cfg)
    writer = AnnotatedVideoWriter(
        output_path=output_video,
        width=cfg.video.target_width,
        height=cfg.video.target_height,
        fps=cfg.video.target_fps,
        show_debug_overlays=show_debug_overlays,
    )
    telemetry = ParquetTelemetryWriter(telemetry_dir=telemetry_dir)

    det_latencies: list[float] = []
    trk_latencies: list[float] = []
    processed = 0
    last_base_ms = 20.0
    t_wall_start = time.perf_counter()

    try:
        frame_wh = (cfg.video.target_width, cfg.video.target_height)
        for frame_idx, ts_sec, frame_bgr in iter_normalized_frames(
            source_video,
            target_w=cfg.video.target_width,
            target_h=cfg.video.target_height,
            target_fps=cfg.video.target_fps,
            max_frames=max_frames,
        ):
            if cancel_check is not None and cancel_check():
                if store is not None:
                    store.mark_failed(rid, "cancelled", "Cancelled by user")
                raise RuntimeError("Run cancelled by user")

            allowed_tiles = (
                engine.budget.allowed_extra_tiles(last_base_ms)
                if cfg.tracker.enable_budget_controller
                else cfg.tiling.max_extra_tiles
            )
            inf_res = vision.run_frame(adapter, frame_bgr, frame_idx, allowed_extra_tiles=allowed_tiles)
            last_base_ms = inf_res.base_latency_ms

            trk_out = engine.step(
                frame_idx=frame_idx,
                frame_bgr=frame_bgr,
                detections=inf_res.detections,
                frame_wh=frame_wh,
                dt=1.0 / cfg.video.target_fps,
                detector=adapter,
            )

            writer.write_frame(
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                timestamp_sec=ts_sec,
                active_tracks=trk_out.active_tracks,
                public_tracks=trk_out.public_tracks,
            )

            det_rows = [
                {
                    "det_idx": di,
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": float(d.confidence),
                    "x1": float(d.x1),
                    "y1": float(d.y1),
                    "x2": float(d.x2),
                    "y2": float(d.y2),
                    "is_tiny": d.is_tiny(cfg.detector.tiny_area_px),
                    "source_pass": d.source_pass,
                }
                for di, d in enumerate(inf_res.detections)
            ]

            trk_rows = []
            stat_count = 0
            occ_count = 0
            for t in trk_out.active_tracks:
                if t.motion.state == MotionState.STATIONARY:
                    stat_count += 1
                if t.missed_frames > 0:
                    occ_count += 1
                x1, y1, x2, y2 = t.current_xyxy()
                prov = t.history_provenance[-1] if t.history_provenance else "observed"
                trk_rows.append(
                    {
                        "track_id": t.track_id,
                        "public_id": t.public_id,
                        "class_name": t.class_name,
                        "identity_state": str(t.identity_state),
                        "motion_state": str(t.motion.state),
                        "is_public": t.is_public,
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "vx": float(t.kalman.mean[4]),
                        "vy": float(t.kalman.mean[5]),
                        "health_score": float(t.health_score),
                        "missed_frames": int(t.missed_frames),
                        "provenance": prov,
                    }
                )

            ev_rows = [
                {
                    "frame_idx": e.frame_idx,
                    "timestamp_sec": e.timestamp_sec,
                    "track_id": e.track_id,
                    "public_id": e.public_id,
                    "event_type": e.event_type,
                    "reason": e.reason,
                    "cost": float(e.cost) if e.cost is not None else None,
                    "confidence": float(e.confidence) if e.confidence is not None else None,
                    "provenance": e.provenance,
                }
                for e in trk_out.events
            ]

            tiny_count = sum(1 for d in inf_res.detections if d.is_tiny(cfg.detector.tiny_area_px))
            fm_row = {
                "det_count": len(inf_res.detections),
                "tiny_det_count": tiny_count,
                "active_tracks": len(trk_out.active_tracks),
                "public_moving_tracks": len(trk_out.public_tracks),
                "stationary_suppressed": stat_count,
                "occluded_tracks": occ_count,
                "det_latency_ms": float(inf_res.total_latency_ms),
                "tracker_latency_ms": float(trk_out.tracker_latency_ms),
                "total_latency_ms": float(inf_res.total_latency_ms + trk_out.tracker_latency_ms),
                "scene_dx": float(trk_out.scene_motion.dx),
                "scene_dy": float(trk_out.scene_motion.dy),
                "scene_reliable": bool(trk_out.scene_motion.reliable),
            }

            reg_rows = [
                {
                    "region_id": r.region_id,
                    "x1": r.x1,
                    "y1": r.y1,
                    "x2": r.x2,
                    "y2": r.y2,
                    "reason": r.reason,
                    "latency_ms": float(r.latency_ms),
                    "det_count": r.det_count,
                }
                for r in inf_res.regions
            ]

            telemetry.add_frame_telemetry(
                run_id=rid,
                frame_idx=frame_idx,
                timestamp_sec=ts_sec,
                detections=det_rows,
                track_states=trk_rows,
                track_events=ev_rows,
                frame_metric=fm_row,
                inference_regions=reg_rows,
            )

            det_latencies.append(inf_res.total_latency_ms)
            trk_latencies.append(trk_out.tracker_latency_ms)
            processed += 1

            if processed % 10 == 0 or processed == est_frames:
                if store is not None:
                    store.update_progress(rid, "running", processed, max(est_frames, processed))
                if progress_cb is not None:
                    progress_cb(processed, max(est_frames, processed))

    except Exception as exc:
        writer.close()
        if store is not None and "cancelled" not in str(exc).lower():
            store.mark_failed(rid, "failed", str(exc))
        raise

    final_video = writer.close()
    wall_time = max(1e-6, time.perf_counter() - t_wall_start)
    achieved_fps = processed / wall_time

    all_tracks = engine.all_known_tracks()
    public_count = sum(1 for t in all_tracks if t.is_public)
    stat_suppressed = sum(1 for t in all_tracks if not t.is_public and t.motion.state == MotionState.STATIONARY)

    eval_rows = [
        {"split": "runtime", "metric_name": "achieved_fps", "metric_value": achieved_fps, "notes": adapter.device_used},
        {"split": "runtime", "metric_name": "wall_time_sec", "metric_value": wall_time, "notes": "end-to-end"},
        {"split": "runtime", "metric_name": "public_tracks", "metric_value": float(public_count), "notes": "confirmed moving"},
        {"split": "runtime", "metric_name": "stationary_suppressed", "metric_value": float(stat_suppressed), "notes": "internal only"},
    ]
    telemetry.flush_all(evaluation_rows=eval_rows)

    out_sha = sha256_file(final_video)
    if store is not None:
        store.mark_completed(
            run_id=rid,
            processed_frames=processed,
            achieved_fps=achieved_fps,
            wall_time_sec=wall_time,
            output_video_path=str(final_video),
            output_video_sha256=out_sha,
        )

    return RunSummary(
        run_id=rid,
        status="completed",
        total_frames=processed,
        achieved_fps=round(achieved_fps, 2),
        wall_time_sec=round(wall_time, 2),
        device=adapter.device_used,
        det_p50_ms=round(float(np.percentile(det_latencies, 50)) if det_latencies else 0.0, 2),
        det_p95_ms=round(float(np.percentile(det_latencies, 95)) if det_latencies else 0.0, 2),
        trk_p50_ms=round(float(np.percentile(trk_latencies, 50)) if trk_latencies else 0.0, 2),
        trk_p95_ms=round(float(np.percentile(trk_latencies, 95)) if trk_latencies else 0.0, 2),
        output_video_path=final_video,
        telemetry_dir=telemetry_dir,
        public_track_count=public_count,
        stationary_suppressed_count=stat_suppressed,
    )
