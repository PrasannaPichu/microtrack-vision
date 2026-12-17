"""Run ablations A..E on Saigon 720p/10fps slice + synthetic labeled benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from microtrack.config import PipelineConfig
from microtrack.eval.fault_injection import generate_synthetic_traffic_scenario
from microtrack.eval.metrics import PredictedBox, evaluate_tracking
from microtrack.runner import execute_pipeline_run
from microtrack.tracker.engine import MicroTrackerEngine


def run_synthetic_eval() -> dict:
    cfg = PipelineConfig()
    cfg.tracker.enable_scene_motion = False
    engine = MicroTrackerEngine(cfg)
    scenario = generate_synthetic_traffic_scenario(num_frames=80, seed=42)
    preds: list[PredictedBox] = []
    for fidx, dets in enumerate(scenario.frames_detections):
        out = engine.step(fidx, None, dets, scenario.frame_wh, dt=0.1)
        for trk in out.public_tracks:
            if trk.missed_frames == 0:
                x1, y1, x2, y2 = trk.current_xyxy()
                preds.append(PredictedBox(fidx, trk.public_id or trk.track_id, trk.class_id, x1, y1, x2, y2))
    return evaluate_tracking(scenario.ground_truth, preds, iou_thresh=0.45)


def main() -> None:
    src = Path("data/normalized/saigon_720p_10fps.mp4")
    ablations = [
        ("A_baseline_full_frame", "baseline", False, False, False),
        ("B_fixed_overlap_tile", "fixed_tile", False, False, False),
        ("C_adaptive_vision", "adaptive", False, False, False),
        ("D_adaptive_temporal_decision", "adaptive", True, False, False),
        ("E_full_scene_motion_rewind", "adaptive", True, True, True),
    ]

    results = []
    for name, mode, dec_buf, scene_m, rewind in ablations:
        cfg = PipelineConfig()
        cfg.detector.model_name = "yolo26s"
        cfg.detector.input_size = 960
        cfg.tiling.mode = mode
        cfg.tracker.enable_decision_buffer = dec_buf
        cfg.tracker.enable_scene_motion = scene_m
        cfg.tracker.enable_rewind_recovery = rewind

        summary = execute_pipeline_run(
            source_video=src,
            cfg=cfg,
            run_id=f"ablation_{name}",
            max_frames=60,
        )
        row = {
            "ablation": name,
            "mode": mode,
            "frames": summary.total_frames,
            "achieved_fps": summary.achieved_fps,
            "det_p50_ms": summary.det_p50_ms,
            "det_p95_ms": summary.det_p95_ms,
            "trk_p50_ms": summary.trk_p50_ms,
            "public_tracks": summary.public_track_count,
        }
        results.append(row)
        print(json.dumps(row))

    synth = run_synthetic_eval()
    report = {"saigon_60f_ablations": results, "synthetic_labeled_eval": synth}
    Path("data/ablation_report.json").write_text(json.dumps(report, indent=2))
    print("SYNTHETIC:", json.dumps(synth))


if __name__ == "__main__":
    main()
