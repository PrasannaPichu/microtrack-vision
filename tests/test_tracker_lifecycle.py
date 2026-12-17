
from microtrack.config import PipelineConfig
from microtrack.detector.base import Detection
from microtrack.eval.fault_injection import generate_synthetic_traffic_scenario
from microtrack.eval.metrics import PredictedBox, evaluate_tracking
from microtrack.tracker.engine import MicroTrackerEngine
from microtrack.tracker.motion_state import MotionState


def test_synthetic_crossing_occlusion_stationary_suppression() -> None:
    cfg = PipelineConfig()
    cfg.tracker.enable_scene_motion = False
    engine = MicroTrackerEngine(cfg)
    scenario = generate_synthetic_traffic_scenario(num_frames=80, seed=42)

    pred_boxes: list[PredictedBox] = []
    for fidx, dets in enumerate(scenario.frames_detections):
        out = engine.step(fidx, None, dets, scenario.frame_wh, dt=0.1)
        for trk in out.public_tracks:
            if trk.missed_frames == 0:
                x1, y1, x2, y2 = trk.current_xyxy()
                pred_boxes.append(
                    PredictedBox(
                        frame_idx=fidx,
                        track_id=trk.public_id or trk.track_id,
                        class_id=trk.class_id,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

    metrics = evaluate_tracking(scenario.ground_truth, pred_boxes, iou_thresh=0.45)
    assert metrics["stationary_fp"] == 0, f"Stationary vehicle leaked into public tracks: {metrics}"
    assert metrics["id_switches"] == 0, f"Unexpected ID switches across crossing/occlusion: {metrics}"
    assert metrics["recall"] >= 0.80
    assert metrics["precision"] >= 0.90
    assert metrics["tiny_recall"] is not None and metrics["tiny_recall"] >= 0.80


def test_temp_stop_then_resume_preserves_public_id() -> None:
    cfg = PipelineConfig()
    cfg.tracker.enable_scene_motion = False
    cfg.tracker.stationary_timeout = 12
    engine = MicroTrackerEngine(cfg)

    seen_ids = set()
    for f in range(30):
        if f < 10:
            cx = 100.0 + f * 10.0
        elif f < 16:
            cx = 190.0  # temporary stop for 6 frames (< stationary_timeout=12)
        else:
            cx = 190.0 + (f - 15) * 10.0
        det = Detection(cx - 12, 200.0, cx + 12, 228.0, 0.85, 3, "motorcycle")
        out = engine.step(f, None, [det], (1280, 720), dt=0.1)
        for t in out.public_tracks:
            seen_ids.add(t.public_id)

    assert len(seen_ids) == 1, f"Expected same public ID after temp stop & resume, got {seen_ids}"


def test_weak_detections_require_temporal_accumulation_and_motion() -> None:
    cfg = PipelineConfig()
    cfg.tracker.enable_scene_motion = False
    engine = MicroTrackerEngine(cfg)

    # Single-frame weak noise should never become a public track
    noise = Detection(400, 400, 420, 424, 0.18, 3, "motorcycle")
    out = engine.step(0, None, [noise], (1280, 720), dt=0.1)
    assert len(out.public_tracks) == 0

    # Stationary weak/strong detections should remain suppressed
    for f in range(1, 20):
        stat = Detection(500, 500, 524, 528, 0.80, 3, "motorcycle")
        out = engine.step(f, None, [stat], (1280, 720), dt=0.1)
        assert len(out.public_tracks) == 0
    assert any(t.motion.state == MotionState.STATIONARY for t in engine.all_known_tracks())
