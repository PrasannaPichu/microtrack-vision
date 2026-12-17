"""End-to-end tests for Live Camera sessions, Segment Recording, Time-Range Replay, Export, Retention, and Reconciliation."""

from __future__ import annotations

import base64
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from microtrack.api.app import create_app
from microtrack.detector.base import Detection, DetectorAdapter


class _MockMovingAndStationaryDetector(DetectorAdapter):
    """Deterministic detector yielding 1 moving bike and 1 parked bike for live-to-replay proof."""

    @property
    def name(self) -> str:
        return "mock"

    @property
    def device_used(self) -> str:
        return "cpu"

    @property
    def weights_sha256(self) -> str:
        return "mocksha"

    def detect(self, image_bgr: np.ndarray, conf_thresh: float = 0.10, imgsz: int = 960, source_pass: str = "full_frame") -> list[Detection]:
        # Frame-independent stationary bike at (60, 420)-(110, 470)
        # Plus moving bike whose x shifts based on pixel marker encoded in top-left pixel
        step = int(image_bgr[0, 0, 0])
        mx = 140 + step * 14
        return [
            Detection(x1=60.0, y1=220.0, x2=110.0, y2=270.0, confidence=0.88, class_id=3, class_name="motorcycle"),
            Detection(x1=float(mx), y1=160.0, x2=float(mx + 42), y2=202.0, confidence=0.91, class_id=3, class_name="motorcycle"),
        ]


def _encode_frame(step: int, w: int = 640, h: int = 360) -> str:
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    img[0, 0, 0] = step % 250
    mx = 140 + step * 14
    cv2.rectangle(img, (60, 220), (110, 270), (200, 180, 60), -1)
    cv2.rectangle(img, (mx, 160), (mx + 42, 202), (60, 220, 180), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_live_camera_to_replay_export_end_to_end(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "data", weights_dir=tmp_path / "weights", frontend_dist=tmp_path / "no_dist")
    app.state.live_manager._detector = _MockMovingAndStationaryDetector()

    with TestClient(app) as client:
        # 1. Camera registration: credential masking & allowlist enforcement
        bad_cam = client.post("/api/v1/cameras", json={
            "camera_id": "bad_ext",
            "name": "External",
            "source_type": "rtsp",
            "source_uri": "rtsp://user:secret@example.com:554/stream",
        })
        assert bad_cam.status_code == 400

        good_cam = client.post("/api/v1/cameras", json={
            "camera_id": "cam_test_1",
            "name": "Saigon Gate 1",
            "source_type": "rtsp",
            "source_uri": "rtsp://admin:supersecret@192.168.1.25:554/h264",
        })
        assert good_cam.status_code == 200
        assert "supersecret" not in good_cam.text
        assert "***@192.168.1.25:554/h264" in good_cam.json()["source_uri_masked"]

        # 2. Start live session with opt-in recording; duplicate start rejected
        sess = client.post("/api/v1/live/sessions", json={
            "camera_id": "browser_default",
            "recording_enabled": True,
            "mode": "baseline",
        })
        assert sess.status_code == 200
        sid = sess.json()["session_id"]

        dup = client.post("/api/v1/live/sessions", json={"camera_id": "browser_default", "recording_enabled": False})
        assert dup.status_code == 400

        # 3. Stream 12 frames (including 1 overload skip_inference=True)
        t0 = datetime.now(UTC) - timedelta(seconds=5)
        last_res = None
        for i in range(12):
            ts = (t0 + timedelta(milliseconds=100 * i)).isoformat()
            r = client.post(f"/api/v1/live/sessions/{sid}/frame", json={
                "jpeg_b64": _encode_frame(i),
                "capture_ts_utc": ts,
                "skip_inference": (i == 5),
            })
            assert r.status_code == 200
            last_res = r.json()

        assert last_res is not None
        assert last_res["dropped_inference_frames"] == 1
        assert last_res["recording_active"] is True
        assert last_res["stationary_suppressed_count"] >= 1
        assert len(last_res["tracks"]) >= 1

        # 4. Stop session -> finalizes segment
        stopped = client.post(f"/api/v1/live/sessions/{sid}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"

        # 5. Replay validation: inverted/oversized/bad-tz rejected
        inv = client.get("/api/v1/replay/timeline", params={
            "camera_id": "browser_default",
            "start": (t0 + timedelta(seconds=10)).isoformat(),
            "end": t0.isoformat(),
            "tz": "UTC",
        })
        assert inv.status_code == 400

        # Valid timeline query
        s_str = (t0 - timedelta(seconds=1)).isoformat()
        e_str = (t0 + timedelta(seconds=5)).isoformat()
        tl = client.get("/api/v1/replay/timeline", params={
            "camera_id": "browser_default",
            "start": s_str,
            "end": e_str,
            "tz": "UTC",
        })
        assert tl.status_code == 200
        tl_json = tl.json()
        assert len(tl_json["segments"]) == 1
        analysis = client.get("/api/v1/replay/analysis", params={
            "camera_id": "browser_default", "start": s_str, "end": e_str, "tz": "UTC",
        })
        assert analysis.status_code == 200
        summary = analysis.json()
        assert summary["observations"] >= summary["unique_tracks"] >= 1
        assert sum(item["tracks"] for item in summary["classes"]) == summary["unique_tracks"]
        assert tl_json["available_frames"] == 12
        seg_id = tl_json["segments"][0]["segment_id"]

        # Byte-range segment streaming
        seg_v = client.get(f"/api/v1/replay/segments/{seg_id}/video", headers={"Range": "bytes=0-511"})
        assert seg_v.status_code in (200, 206)

        # 6. Export [start, end) with recorded overlays -> verify exported MP4 decodes
        exp = client.post("/api/v1/replay/exports", json={
            "camera_id": "browser_default",
            "start": s_str,
            "end": e_str,
            "timezone": "UTC",
            "include_overlays": True,
        })
        assert exp.status_code == 200
        eid = exp.json()["export_id"]

        final_exp = None
        for _ in range(40):
            jr = client.get(f"/api/v1/replay/exports/{eid}").json()
            if jr["status"] in ("completed", "failed", "cancelled"):
                final_exp = jr
                break
            time.sleep(0.1)
        assert final_exp is not None and final_exp["status"] == "completed", final_exp

        dl = client.get(f"/api/v1/replay/exports/{eid}/video")
        assert dl.status_code == 200
        out_mp4 = tmp_path / "downloaded_export.mp4"
        out_mp4.write_bytes(dl.content)
        cap = cv2.VideoCapture(str(out_mp4))
        ok, frame = cap.read()
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert ok and frame.shape[:2] == (360, 640)
        assert fc >= 10


def test_retention_protection_and_startup_reconciliation(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "data", weights_dir=tmp_path / "weights", frontend_dist=tmp_path / "no_dist")
    live_store = app.state.live_store

    # Create a fake active session, writing segment, orphaned tmp file, and active export job
    live_store.create_session("sess_crash", "browser_default", True, {})
    tmp_file = live_store.media_dir / "browser_default" / "sess_crash" / "seg_orphan.tmp.mp4"
    tmp_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file.write_bytes(b"partial")

    live_store.create_writing_segment("seg_writing", "browser_default", "sess_crash", datetime.now(UTC).isoformat(), "browser_default/sess_crash/seg_writing.mp4", 10.0, 640, 360)

    # Create a ready expired segment + an active export overlapping it -> retention must protect it
    old_file = live_store.media_dir / "browser_default" / "sess_crash" / "seg_old.mp4"
    old_file.write_bytes(b"validmp4bytes")
    live_store.create_writing_segment("seg_old", "browser_default", "sess_crash", "2020-01-01T00:00:00+00:00", "browser_default/sess_crash/seg_old.mp4", 10.0, 640, 360)
    live_store.finalize_segment("seg_old", "2020-01-01T00:00:10+00:00", 10, "abc", 13, "mp4v", status="ready")
    live_store.create_export_job("exp_active", "browser_default", "2020-01-01T00:00:00+00:00", "2020-01-01T00:01:00+00:00", "UTC", True)

    cleanup_res = live_store.run_retention_cleanup()
    assert cleanup_res["protected_segments"] == 1
    assert cleanup_res["deleted_segments"] == 0
    assert old_file.exists()

    # Cancel export, then retention cleanup deletes the expired segment + media file
    live_store.cancel_export_job("exp_active")
    cleanup_res2 = live_store.run_retention_cleanup()
    assert cleanup_res2["deleted_segments"] == 1
    assert not old_file.exists()

    # Startup reconciliation cleans up crashed session, writing segment, and tmp file
    rec = live_store.reconcile_on_startup()
    assert rec["interrupted_sessions"] >= 1
    assert rec["incomplete_segments"] >= 1
    assert rec["removed_tmp_files"] >= 1
    assert not tmp_file.exists()


def test_preset_source_path_and_ist_midnight_replay(tmp_path: Path) -> None:
    from microtrack.live.replay import parse_time_range

    # 1. Verify IST (Asia/Kolkata) midnight-crossing range converts cleanly to UTC
    s_utc, e_utc = parse_time_range("2026-12-16T23:30:00", "2026-12-17T00:30:00", "Asia/Kolkata")
    assert s_utc == "2026-12-16T18:00:00+00:00"
    assert e_utc == "2026-12-16T19:00:00+00:00"

    # 2. Verify preset path resolution does NOT double-prepend data_dir
    data_dir = tmp_path / "data"
    norm_dir = data_dir / "normalized"
    norm_dir.mkdir(parents=True)
    clip = norm_dir / "demo_clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    app = create_app(data_dir=data_dir, weights_dir=tmp_path / "weights", frontend_dist=tmp_path / "no_dist")
    with TestClient(app) as client:
        presets = client.get("/api/v1/videos/presets").json()
        assert len(presets) == 1
        assert presets[0]["path"] == "normalized/demo_clip.mp4"

        # Passing "data/normalized/demo_clip.mp4" or preset_id must resolve without 404
        r1 = client.post("/api/v1/runs", json={"source_path": "data/normalized/demo_clip.mp4", "max_frames": 2})
        assert r1.status_code == 200, r1.text
        r2 = client.post("/api/v1/runs", json={"preset_id": "demo_clip", "max_frames": 2})
        assert r2.status_code == 200, r2.text



def test_approved_road_reader_records_and_serves_preview(tmp_path, monkeypatch):
    """The capture-device boundary is faked. Preview, recorder and SQLite are real."""
    import json

    from microtrack.live import session_manager

    class Capture:
        released = False

        def open(self, uri, backend, options):
            assert uri == "rtsp://192.168.1.50/road"
            assert backend == cv2.CAP_FFMPEG
            assert options
            return True

        def read(self):
            time.sleep(0.03)
            return True, np.zeros((360, 640, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(session_manager.cv2, "VideoCapture", lambda: capture)
    monkeypatch.setenv("MICROTRACK_RTSP_SOURCES", json.dumps({"road": "rtsp://192.168.1.50/road"}))
    app = create_app(data_dir=tmp_path / "data")
    app.state.live_manager._detector = _MockMovingAndStationaryDetector()
    with TestClient(app) as client:
        registered = client.post("/api/v1/cameras", json={
            "camera_id": "road", "name": "Road camera", "source_type": "rtsp",
            "source_uri": "rtsp://192.168.1.50/road",
        })
        assert registered.status_code == 200
        started = client.post("/api/v1/live/sessions", json={
            "camera_id": "road", "recording_enabled": True, "mode": "baseline",
        })
        assert started.status_code == 200
        sid = started.json()["session_id"]
        for _ in range(50):
            preview = client.get(f"/api/v1/live/sessions/{sid}/preview")
            if preview.status_code == 200:
                break
            time.sleep(0.05)
        assert preview.headers["content-type"] == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(preview.content, dtype=np.uint8), cv2.IMREAD_COLOR).shape == (720, 1280, 3)
        assert client.post(f"/api/v1/live/sessions/{sid}/stop").json()["status"] == "stopped"
        assert capture.released
        with app.state.store._connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM recording_frames").fetchone()[0] >= 1
            assert conn.execute("SELECT status FROM recording_segments").fetchone()[0] == "ready"


def test_range_export_uses_frame_sequence_across_irregular_segments(tmp_path):
    import threading

    from microtrack.live.replay import run_export_job
    from microtrack.live.session_manager import SegmentRecorder

    app = create_app(data_dir=tmp_path / "data")
    store = app.state.live_store
    store.create_session("audit-session", "browser_default", True, {})
    recorder = SegmentRecorder(store, "browser_default", "audit-session", segment_max_frames=3)
    start = datetime.now(UTC)
    offsets = [0, 40, 700, 1800, 1900, 2200]
    for frame_idx, offset in enumerate(offsets):
        timestamp = (start + timedelta(milliseconds=offset)).isoformat()
        recorder.write_frame(np.full((64, 96, 3), frame_idx * 35, np.uint8), timestamp, frame_idx)
    requested_start = (start + timedelta(milliseconds=30)).isoformat()
    requested_end = (start + timedelta(milliseconds=1950)).isoformat()
    store.create_export_job("audit-export", "browser_default", requested_start, requested_end, "UTC", False)
    run_export_job(store, "audit-export", threading.Event())
    result = store.get_export_job("audit-export")
    assert result["status"] == "completed", result
    assert result["actual_start_ts_utc"] == (start + timedelta(milliseconds=40)).isoformat()
    assert result["actual_end_ts_utc"] == (start + timedelta(milliseconds=1900)).isoformat()
    cap = cv2.VideoCapture(str(store.media_dir / result["output_path"]))
    lum = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lum.append(round(float(frame.mean()) / 35))
    cap.release()
    assert lum == [1, 2, 3, 4]


def test_default_road_camera_starts_once_and_is_discoverable(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROTRACK_AUTO_CAMERA_ID", "road")
    monkeypatch.setenv("MICROTRACK_AUTO_RECORD", "1")
    app = create_app(data_dir=tmp_path / "data")
    store = app.state.live_store
    store.register_camera("road", "Road", "rtsp", "rtsp://192.168.1.50/road")
    starts = []

    def start(camera_id, recording_enabled=False):
        starts.append(camera_id)
        return store.create_session("auto-test", camera_id, recording_enabled, {})

    monkeypatch.setattr(app.state.live_manager, "start_session", start)
    with TestClient(app) as client:
        expected = {"camera_id": "road", "session_id": "auto-test", "error": None, "recording_enabled": True}
        assert client.get("/api/v1/live/default").json() == expected
        assert client.get("/api/v1/live/default").json() == expected
    assert starts == ["road"]
