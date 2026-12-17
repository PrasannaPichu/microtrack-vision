"""Live Camera session manager with per-session tracker state, bounded inference, and independent recording."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from microtrack.config import PipelineConfig
from microtrack.detector.base import DetectorAdapter
from microtrack.detector.tiling import AdaptiveVisionRunner
from microtrack.detector.yolo_adapter import YoloDetectorAdapter
from microtrack.telemetry.live_store import PUBLIC_PRESET_STREAMS, LiveReplayStore, mask_rtsp_uri
from microtrack.tracker.engine import MicroTrackerEngine
from microtrack.tracker.motion_state import MotionState
from microtrack.video.ingest import letterbox_frame


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SegmentRecorder:
    """Writes captured frames independently to temporary MP4 segments, then finalizes atomically."""

    live_store: LiveReplayStore
    camera_id: str
    session_id: str
    fps: float = 10.0
    segment_max_frames: int = 100
    _writer: Generator[Any, Any, None] | None = None
    _codec: str = "h264"
    _seg_id: str | None = None
    _tmp_path: Path | None = None
    _final_path: Path | None = None
    _storage_key: str | None = None
    _start_ts_utc: str | None = None
    _last_ts_utc: str | None = None
    _frame_count: int = 0
    _capture_frames: list[tuple[int, str]] = field(default_factory=list)
    _width: int = 0
    _height: int = 0
    recording_error: str | None = None

    def _open_new(self, width: int, height: int, capture_ts_utc: str) -> None:
        self._seg_id = f"seg_{uuid.uuid4().hex[:12]}"
        rel_dir = Path(self.camera_id) / self.session_id
        abs_dir = self.live_store.media_dir / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        self._storage_key = str(rel_dir / f"{self._seg_id}.mp4")
        self._final_path = abs_dir / f"{self._seg_id}.mp4"
        self._tmp_path = abs_dir / f"{self._seg_id}.tmp.mp4"
        self._width = width
        self._height = height
        self._start_ts_utc = capture_ts_utc
        self._last_ts_utc = capture_ts_utc
        self._frame_count = 0
        self._capture_frames.clear()

        writer = imageio_ffmpeg.write_frames(
            str(self._tmp_path), size=(width, height), fps=self.fps, codec="libx264",
            pix_fmt_in="bgr24", pix_fmt_out="yuv420p", macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        self._writer = writer

        self.live_store.create_writing_segment(
            segment_id=self._seg_id,
            camera_id=self.camera_id,
            session_id=self.session_id,
            start_ts_utc=capture_ts_utc,
            storage_key=self._storage_key,
            fps=self.fps,
            width=width,
            height=height,
            codec=self._codec,
        )

    def write_frame(self, frame_bgr: np.ndarray, capture_ts_utc: str, frame_idx: int) -> str | None:
        h, w = frame_bgr.shape[:2]
        try:
            if self._writer is None:
                self._open_new(w, h, capture_ts_utc)
            if self._writer is None:
                return None
            if (w, h) != (self._width, self._height):
                frame_bgr = cv2.resize(frame_bgr, (self._width, self._height))
            self._writer.send(np.ascontiguousarray(frame_bgr))
            self._capture_frames.append((frame_idx, capture_ts_utc))
            self._frame_count += 1
            self._last_ts_utc = capture_ts_utc
            seg_id = self._seg_id
            if self._frame_count >= self.segment_max_frames:
                self.finalize_current()
            return seg_id
        except OSError as exc:
            self.recording_error = f"Disk write failed: {exc}"
            self.abort_current()
            return None

    def finalize_current(self) -> None:
        if self._writer is None or self._seg_id is None or self._tmp_path is None or self._final_path is None:
            return
        try:
            self._writer.close()
        finally:
            self._writer = None
        if self._frame_count == 0 or not self._tmp_path.exists():
            if self._tmp_path.exists():
                self._tmp_path.unlink(missing_ok=True)
            self.live_store.finalize_segment(
                segment_id=self._seg_id,
                end_ts_utc=self._last_ts_utc or datetime.now(UTC).isoformat(),
                frame_count=0,
                checksum_sha256="",
                byte_size=0,
                codec=self._codec,
                status="incomplete",
            )
        else:
            self.live_store.save_recording_frames(self._seg_id, self._capture_frames)
            self._tmp_path.replace(self._final_path)
            digest = _sha256_file(self._final_path)
            size = self._final_path.stat().st_size
            self.live_store.finalize_segment(
                segment_id=self._seg_id,
                end_ts_utc=self._last_ts_utc or datetime.now(UTC).isoformat(),
                frame_count=self._frame_count,
                checksum_sha256=digest,
                byte_size=size,
                codec=self._codec,
                status="ready",
            )
        self._seg_id = None
        self._tmp_path = None
        self._final_path = None
        self._frame_count = 0

    def abort_current(self) -> None:
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
            self._writer = None
        if self._tmp_path is not None and self._tmp_path.exists():
            self._tmp_path.unlink(missing_ok=True)
        if self._seg_id is not None:
            self.live_store.finalize_segment(
                segment_id=self._seg_id,
                end_ts_utc=self._last_ts_utc or datetime.now(UTC).isoformat(),
                frame_count=self._frame_count,
                checksum_sha256="",
                byte_size=0,
                codec=self._codec,
                status="incomplete",
            )
        self._seg_id = None


@dataclass
class LiveSessionRuntime:
    session_id: str
    camera_id: str
    recording_enabled: bool
    cfg: PipelineConfig
    tracker: MicroTrackerEngine
    recorder: SegmentRecorder | None
    vision: AdaptiveVisionRunner | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_capture: threading.Event = field(default_factory=threading.Event)
    capture_thread: threading.Thread | None = None
    latest_preview: tuple[bytes, str] | None = None
    latest_detection: dict[str, Any] | None = None
    latest_result: dict[str, Any] | None = None
    frame_idx: int = 0
    processed_frames: int = 0
    dropped_inference_frames: int = 0
    capture_gaps: int = 0
    clock_discontinuities: int = 0
    last_capture_epoch: float | None = None
    last_inference_epoch: float | None = None
    overlay_delays_ms: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    process_times_sec: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    active: bool = True


class LiveSessionManager:
    """Manages active live camera sessions, detector sharing, and bounded inference."""

    def __init__(self, base_cfg: PipelineConfig, live_store: LiveReplayStore, detector: DetectorAdapter | None = None) -> None:
        self.base_cfg = base_cfg
        self.live_store = live_store
        self._detector = detector
        self._det_lock = threading.Lock()
        self._sessions: dict[str, LiveSessionRuntime] = {}
        self._mgr_lock = threading.Lock()

    def _get_detector(self) -> DetectorAdapter:
        with self._det_lock:
            if self._detector is None:
                self._detector = YoloDetectorAdapter(
                    model_name=self.base_cfg.detector.model_name,
                    weights_dir=self.base_cfg.weights_dir,
                    device=self.base_cfg.detector.device,
                    target_class_ids=self.base_cfg.detector.target_class_ids,
                )
            return self._detector

    def start_session(self, camera_id: str, recording_enabled: bool = False, mode: str = "adaptive") -> dict[str, Any]:
        cam = self.live_store.get_camera(camera_id)
        if cam is None:
            raise ValueError(f"Camera '{camera_id}' not found.")
        uri = None
        if cam["source_type"] == "public_hls":
            recording_enabled = False  # Keep recording disabled for public feeds
            preset = PUBLIC_PRESET_STREAMS.get(camera_id)
            if not preset:
                raise ValueError(f"Public preset stream '{camera_id}' is not configured.")
            uri = preset["stream_url"]
        elif cam["source_type"] == "rtsp":
            try:
                sources = json.loads(os.getenv("MICROTRACK_RTSP_SOURCES", "{}"))
                uri = sources.get(camera_id)
                if not isinstance(uri, str):
                    raise ValueError
                masked, _, _ = mask_rtsp_uri(uri)
                if masked != cam["source_uri_masked"]:
                    raise ValueError
            except (ValueError, AttributeError):
                raise ValueError(
                    f"Feed unavailable: operator RTSP stream not configured on server for {cam['name']} "
                    f"(set MICROTRACK_RTSP_SOURCES)."
                ) from None
        with self._mgr_lock:
            for s in self._sessions.values():
                if s.camera_id == camera_id and s.active:
                    raise ValueError(f"Camera '{camera_id}' already has an active live session ({s.session_id}).")

            session_id = f"live_{uuid.uuid4().hex[:12]}"
            cfg = self.base_cfg.model_copy(deep=True)
            if mode in ("baseline", "fixed_tile", "adaptive"):
                cfg.tiling.mode = mode  # type: ignore[assignment]
            cfg.tracker.enable_rewind_recovery = False  # Keep offline rewind out of live path

            recorder = (
                SegmentRecorder(live_store=self.live_store, camera_id=camera_id, session_id=session_id, fps=10.0)
                if recording_enabled
                else None
            )
            rt = LiveSessionRuntime(
                session_id=session_id,
                camera_id=camera_id,
                recording_enabled=recording_enabled,
                cfg=cfg,
                tracker=MicroTrackerEngine(cfg),
                recorder=recorder,
                vision=AdaptiveVisionRunner(cfg.detector, cfg.tiling),
            )
            session = self.live_store.create_session(session_id, camera_id, recording_enabled, cfg.model_dump(mode="json"))
            self._sessions[session_id] = rt
            if uri is not None:
                rt.capture_thread = threading.Thread(
                    target=self._capture_road_stream, args=(rt, uri), daemon=True,
                    name=f"road-camera-{session_id}",
                )
                rt.capture_thread.start()
            return session

    def latest_detection(self, session_id: str) -> dict[str, Any]:
        with self._mgr_lock:
            runtime = self._sessions.get(session_id)
            return dict(runtime.latest_detection or {}) if runtime else {}

    def latest_preview(self, session_id: str) -> tuple[bytes, str] | None:
        with self._mgr_lock:
            runtime = self._sessions.get(session_id)
            return runtime.latest_preview if runtime else None

    def get_runtime_metrics(self, session_id: str) -> dict[str, Any] | None:
        with self._mgr_lock:
            rt = self._sessions.get(session_id)
        if rt is None:
            return None
        res = rt.latest_result or {}
        return {
            "processed_fps": res.get("processed_fps", 0.0),
            "processed_frames": rt.processed_frames,
            "dropped_inference_frames": rt.dropped_inference_frames,
            "overlay_delay_ms": res.get("overlay_delay_ms", 0.0),
            "stationary_suppressed_count": res.get("stationary_suppressed_count", 0),
            "capture_ts_utc": res.get("capture_ts_utc"),
            "tracks": res.get("tracks", []),
        }

    def _capture_road_stream(self, runtime: LiveSessionRuntime, uri: str) -> None:
        """Read an operator-configured stream and process sampled frames in order."""
        capture = cv2.VideoCapture()
        failed = False
        try:
            options = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000]
            if not capture.open(uri, cv2.CAP_FFMPEG, options):
                raise RuntimeError("Camera connection failed")
            next_capture = 0.0
            while not runtime.stop_capture.is_set():
                ok, frame = capture.read()
                if runtime.stop_capture.is_set():
                    break
                if not ok:
                    raise RuntimeError("Camera disconnected")
                now = time.monotonic()
                if now < next_capture:
                    continue
                next_capture = now + 0.1
                frame = letterbox_frame(frame)
                result = self.process_frame(runtime.session_id, frame, datetime.now(UTC).isoformat())
                runtime.latest_result = result
                preview = frame.copy()
                for track in result["tracks"]:
                    x1, y1, x2, y2 = map(int, track["xyxy"])
                    color = (217, 241, 20)
                    cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(preview, f"ID {track['public_id']}", (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                encoded, jpeg = cv2.imencode(".jpg", preview)
                if encoded:
                    runtime.latest_preview = jpeg.tobytes(), result["capture_ts_utc"]
                    runtime.latest_detection = result
        except Exception:
            failed = not runtime.stop_capture.is_set()
        finally:
            capture.release()
            if failed:
                self.stop_session(runtime.session_id, reason="failed",
                                  error_message="Road camera stream could not be opened or was interrupted.")

    def stop_session(self, session_id: str, reason: str = "stopped", error_message: str | None = None) -> dict[str, Any] | None:
        with self._mgr_lock:
            rt = self._sessions.get(session_id)
        if rt is not None:
            rt.stop_capture.set()
            if rt.capture_thread is not None and rt.capture_thread is not threading.current_thread():
                rt.capture_thread.join(timeout=5)
            with rt.lock:
                rt.active = False
                if rt.recorder is not None:
                    rt.recorder.finalize_current()
                avg_delay = float(np.mean(rt.overlay_delays_ms)) if rt.overlay_delays_ms else 0.0
                self.live_store.update_session_metrics(
                    session_id,
                    rt.processed_frames,
                    rt.dropped_inference_frames,
                    rt.capture_gaps,
                    rt.clock_discontinuities,
                    avg_delay,
                )
        with self._mgr_lock:
            self._sessions.pop(session_id, None)
        return self.live_store.stop_session(session_id, status=reason, error_message=error_message)

    def process_frame(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        capture_ts_utc: str | None = None,
        skip_inference: bool = False,
    ) -> dict[str, Any]:
        with self._mgr_lock:
            rt = self._sessions.get(session_id)
        if rt is None or not rt.active:
            raise ValueError(f"Live session '{session_id}' is not active.")

        t_recv = time.perf_counter()
        if capture_ts_utc:
            dt_obj = datetime.fromisoformat(capture_ts_utc.replace("Z", "+00:00"))
            cap_epoch = dt_obj.timestamp()
            cap_iso = dt_obj.astimezone(UTC).isoformat()
        else:
            now_dt = datetime.now(UTC)
            cap_epoch = now_dt.timestamp()
            cap_iso = now_dt.isoformat()

        with rt.lock:
            if not rt.active or rt.stop_capture.is_set():
                raise ValueError("Live session has stopped.")
            idx = rt.frame_idx
            rt.frame_idx += 1

            # 1. Independent recording (runs even if inference is skipped under overload)
            seg_id = None
            rec_err = None
            if rt.recorder is not None:
                seg_id = rt.recorder.write_frame(frame_bgr, cap_iso, idx)
                rec_err = rt.recorder.recording_error

            # 2. Compute actual elapsed dt from capture timestamps
            dt_eff = rt.cfg.tracker.dt
            if rt.last_capture_epoch is not None:
                raw_dt = cap_epoch - rt.last_capture_epoch
                if raw_dt <= 0.0:
                    rt.clock_discontinuities += 1
                    dt_eff = rt.cfg.tracker.dt
                elif raw_dt > 2.0:
                    rt.capture_gaps += 1
                    dt_eff = 1.0
                else:
                    dt_eff = max(0.02, min(1.0, raw_dt))
            rt.last_capture_epoch = cap_epoch

            # Bounded queue semantics: if caller signals overload/skip, drop inference but keep recording
            if skip_inference:
                rt.dropped_inference_frames += 1
                return {
                    "session_id": session_id,
                    "frame_idx": idx,
                    "capture_ts_utc": cap_iso,
                    "inference_skipped": True,
                    "dropped_inference_frames": rt.dropped_inference_frames,
                    "recording_active": rt.recording_enabled,
                    "segment_id": seg_id,
                    "recording_error": rec_err,
                    "tracks": [],
                }

            if rt.last_inference_epoch is not None:
                elapsed = cap_epoch - rt.last_inference_epoch
                dt_eff = max(0.02, min(1.0, elapsed)) if elapsed > 0 else rt.cfg.tracker.dt
            rt.last_inference_epoch = cap_epoch

            h, w = frame_bgr.shape[:2]
            det_adapter = self._get_detector()
            with self._det_lock:
                vision = rt.vision or AdaptiveVisionRunner(rt.cfg.detector, rt.cfg.tiling)
                tiled_res = vision.run_frame(det_adapter, frame_bgr, frame_idx=idx, allowed_extra_tiles=4)
                dets = tiled_res.detections

            out = rt.tracker.step(
                frame_idx=idx,
                frame_bgr=frame_bgr,
                detections=dets,
                frame_wh=(w, h),
                dt=dt_eff,
                detector=None,
            )
            rt.processed_frames += 1
            delay_ms = (time.perf_counter() - t_recv) * 1000.0
            rt.overlay_delays_ms.append(delay_ms)
            rt.process_times_sec.append(cap_epoch)

            # Persist live track observations & events
            trk_rows = []
            vis_tracks = []
            for trk in out.public_tracks:
                if trk.missed_frames == 0 and trk.motion.state == MotionState.MOVING:
                    x1, y1, x2, y2 = trk.current_xyxy()
                    prov = trk.history_provenance[-1] if trk.history_provenance else "observed"
                    trk_rows.append((
                        session_id,
                        rt.camera_id,
                        idx,
                        cap_iso,
                        trk.track_id,
                        trk.public_id,
                        trk.class_name,
                        str(trk.identity_state),
                        str(trk.motion.state),
                        prov,
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                        float(trk.kalman.mean[4]),
                        float(trk.kalman.mean[5]),
                        float(trk.health_score),
                        int(trk.missed_frames),
                    ))
                    vis_tracks.append({
                        "track_id": trk.track_id,
                        "public_id": trk.public_id,
                        "class_name": trk.class_name,
                        "motion_state": str(trk.motion.state),
                        "provenance": prov,
                        "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "health_score": round(float(trk.health_score), 3),
                    })
            self.live_store.insert_live_tracks(trk_rows)

            ev_rows = [
                (session_id, idx, cap_iso, ev.track_id, ev.public_id, ev.event_type, ev.reason, ev.confidence)
                for ev in out.events
            ]
            self.live_store.insert_live_events(ev_rows)

            avg_delay = float(np.mean(rt.overlay_delays_ms))
            self.live_store.update_session_metrics(
                session_id,
                rt.processed_frames,
                rt.dropped_inference_frames,
                rt.capture_gaps,
                rt.clock_discontinuities,
                avg_delay,
            )

            fps_val = 0.0
            if len(rt.process_times_sec) >= 2:
                span = rt.process_times_sec[-1] - rt.process_times_sec[0]
                if span > 0.01:
                    fps_val = (len(rt.process_times_sec) - 1) / span

            return {
                "session_id": session_id,
                "camera_id": rt.camera_id,
                "frame_idx": idx,
                "capture_ts_utc": cap_iso,
                "frame_wh": [w, h],
                "processed_fps": round(fps_val, 2),
                "processed_frames": rt.processed_frames,
                "dropped_inference_frames": rt.dropped_inference_frames,
                "capture_gaps": rt.capture_gaps,
                "clock_discontinuities": rt.clock_discontinuities,
                "overlay_delay_ms": round(delay_ms, 2),
                "recording_active": rt.recording_enabled,
                "segment_id": seg_id,
                "recording_error": rec_err,
                "tracks": vis_tracks,
                "stationary_suppressed_count": sum(
                    1 for t in out.active_tracks if t.motion.state == MotionState.STATIONARY
                ),
            }

    def shutdown(self) -> None:
        with self._mgr_lock:
            ids = [sid for sid, rt in self._sessions.items() if rt.active]
        for sid in ids:
            self.stop_session(sid, reason="interrupted")
