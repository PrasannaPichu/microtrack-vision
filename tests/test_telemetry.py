from pathlib import Path

from microtrack.telemetry.heatmaps import compute_spatial_heatmaps
from microtrack.telemetry.passport import build_motion_passport
from microtrack.telemetry.storage import (
    ParquetTelemetryWriter,
    RunMetadataStore,
    query_frame_inspector,
    query_frame_metrics,
    query_tracks_summary,
)


def test_sqlite_and_parquet_polars_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "microtrack.db"
    store = RunMetadataStore(db_path)
    tdir = tmp_path / "runs" / "r1" / "telemetry"

    store.create_run(
        run_id="r1",
        source_filename="clip.mp4",
        source_path="/tmp/clip.mp4",
        source_sha256="abc123",
        config_json="{}",
        config_sha256="cfg123",
        weights_sha256="w123",
        device="cpu",
        hardware_info={"os": "macOS"},
        total_frames=2,
        telemetry_dir=str(tdir),
    )

    writer = ParquetTelemetryWriter(tdir)
    for fidx in range(2):
        writer.add_frame_telemetry(
            run_id="r1",
            frame_idx=fidx,
            timestamp_sec=fidx * 0.1,
            detections=[
                {
                    "det_idx": 0,
                    "class_id": 3,
                    "class_name": "motorcycle",
                    "confidence": 0.85,
                    "x1": 100.0 + fidx * 10,
                    "y1": 200.0,
                    "x2": 124.0 + fidx * 10,
                    "y2": 228.0,
                    "is_tiny": True,
                    "source_pass": "full_frame",
                }
            ],
            track_states=[
                {
                    "track_id": 1,
                    "public_id": 1,
                    "class_name": "motorcycle",
                    "identity_state": "confirmed",
                    "motion_state": "moving",
                    "is_public": True,
                    "x1": 100.0 + fidx * 10,
                    "y1": 200.0,
                    "x2": 124.0 + fidx * 10,
                    "y2": 228.0,
                    "vx": 10.0,
                    "vy": 0.0,
                    "health_score": 0.9,
                    "missed_frames": 0,
                    "provenance": "observed",
                }
            ],
            track_events=[
                {
                    "frame_idx": fidx,
                    "timestamp_sec": fidx * 0.1,
                    "track_id": 1,
                    "public_id": 1,
                    "event_type": "matched",
                    "reason": "cost=0.12",
                    "cost": 0.12,
                    "confidence": 0.85,
                    "provenance": "full_frame",
                }
            ],
            frame_metric={
                "det_count": 1,
                "tiny_det_count": 1,
                "active_tracks": 1,
                "public_moving_tracks": 1,
                "stationary_suppressed": 0,
                "occluded_tracks": 0,
                "det_latency_ms": 15.0,
                "tracker_latency_ms": 1.2,
                "total_latency_ms": 16.2,
                "scene_dx": 0.0,
                "scene_dy": 0.0,
                "scene_reliable": False,
            },
            inference_regions=[
                {
                    "region_id": "full_frame",
                    "x1": 0,
                    "y1": 0,
                    "x2": 1280,
                    "y2": 720,
                    "reason": "base_full_frame",
                    "latency_ms": 15.0,
                    "det_count": 1,
                }
            ],
        )
    paths = writer.flush_all()
    assert all(p.exists() for p in paths.values())

    store.mark_completed("r1", 2, 10.0, 0.2, "/tmp/out.mp4", "outsha")
    run_row = store.get_run("r1")
    assert run_row is not None and run_row["status"] == "completed"

    assert len(query_frame_metrics(tdir)) == 2
    assert len(query_tracks_summary(tdir)) == 1
    insp = query_frame_inspector(tdir, 0)
    assert len(insp["detections"]) == 1
    passport = build_motion_passport(tdir, 1)
    assert passport is not None and passport["duration_frames"] == 2
    heatmaps = compute_spatial_heatmaps(tdir)
    assert heatmaps["grid_cols"] == 32 and heatmaps["grid_rows"] == 18
