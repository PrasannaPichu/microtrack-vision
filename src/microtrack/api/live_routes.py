"""FastAPI routes for Live Camera sessions, Time-Range Replay, Exports, Retention, and Audit."""

from __future__ import annotations

import base64
import json
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from microtrack.live.replay import build_replay_timeline, parse_time_range, run_export_job
from microtrack.live.session_manager import LiveSessionManager
from microtrack.telemetry.live_store import LiveReplayStore

live_router = APIRouter(prefix="/api/v1")

_export_cancels: dict[str, threading.Event] = {}
_export_lock = threading.Lock()
_export_slots = threading.BoundedSemaphore(2)


class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=1, max_length=120)
    source_type: str = Field(default="browser", pattern=r"^(browser|rtsp)$")
    source_uri: str | None = None


class StartLiveSessionRequest(BaseModel):
    camera_id: str = "browser_default"
    recording_enabled: bool = False
    mode: str = "adaptive"


class LiveFrameRequest(BaseModel):
    jpeg_b64: str = Field(max_length=4_000_000)
    capture_ts_utc: str | None = None
    skip_inference: bool = False


class CreateExportRequest(BaseModel):
    camera_id: str = "browser_default"
    start: str
    end: str
    timezone: str = "UTC"
    include_overlays: bool = True


class RetentionUpdateRequest(BaseModel):
    max_age_hours: int = Field(..., ge=1, le=8760)
    max_storage_mb: int = Field(..., ge=64, le=1048576)


def _stores(request: Request) -> tuple[LiveReplayStore, LiveSessionManager]:
    return request.app.state.live_store, request.app.state.live_manager


def _decode_b64_frame(jpeg_b64: str) -> np.ndarray:
    raw_b64 = jpeg_b64.split(",", 1)[-1]
    buf = base64.b64decode(raw_b64, validate=True)
    arr = np.frombuffer(buf, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image frame bytes.")
    return frame


@live_router.get("/cameras")
def list_cameras(request: Request) -> list[dict[str, Any]]:
    live_store, _ = _stores(request)
    return live_store.list_cameras()


@live_router.post("/cameras")
def register_camera(req: CameraCreateRequest, request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    try:
        return live_store.register_camera(req.camera_id, req.name, req.source_type, req.source_uri)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@live_router.post("/live/sessions")
def start_live_session(req: StartLiveSessionRequest, request: Request) -> dict[str, Any]:
    _, mgr = _stores(request)
    try:
        return mgr.start_session(req.camera_id, recording_enabled=req.recording_enabled, mode=req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@live_router.get("/live/default")
def default_live_session(request: Request) -> dict[str, Any]:
    info = dict(request.app.state.default_live)
    if info["session_id"]:
        store, _ = _stores(request)
        session = store.get_session(info["session_id"])
        if session and session["status"] == "active":
            info["recording_enabled"] = bool(session["recording_enabled"])
        else:
            info["session_id"] = None
            if session:
                info["error"] = session["error_message"]
    return info


@live_router.get("/live/sessions")
def list_live_sessions(request: Request, camera_id: str | None = None) -> list[dict[str, Any]]:
    live_store, _ = _stores(request)
    return live_store.list_sessions(camera_id=camera_id)


@live_router.get("/live/sessions/{session_id}")
def get_live_session(session_id: str, request: Request) -> dict[str, Any]:
    live_store, mgr = _stores(request)
    sess = live_store.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Live session not found.")
    rt_metrics = mgr.get_runtime_metrics(session_id)
    out = dict(sess)
    if rt_metrics is not None:
        out.update(rt_metrics)
    if out["status"] == "active":
        out["feed_state"] = "receiving" if (out.get("processed_frames") or 0) > 0 else "connecting"
    elif out["status"] == "failed":
        out["feed_state"] = "unavailable"
    else:
        out["feed_state"] = "stopped"
    return out


@live_router.get("/live/sessions/{session_id}/preview")
def live_preview(session_id: str, request: Request) -> Response:
    _, manager = _stores(request)
    frame = manager.latest_preview(session_id)
    if frame is None:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    jpeg, capture_time = frame
    return Response(jpeg, media_type="image/jpeg", headers={
        "Cache-Control": "no-store", "X-Capture-Timestamp": capture_time,
    })


@live_router.post("/live/sessions/{session_id}/stop")
def stop_live_session(session_id: str, request: Request) -> dict[str, Any]:
    live_store, mgr = _stores(request)
    sess = live_store.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Live session not found.")
    return mgr.stop_session(session_id, reason="stopped") or sess


@live_router.post("/live/sessions/{session_id}/frame")
def submit_live_frame(session_id: str, req: LiveFrameRequest, request: Request) -> dict[str, Any]:
    _, mgr = _stores(request)
    try:
        frame = _decode_b64_frame(req.jpeg_b64)
        return mgr.process_frame(
            session_id,
            frame,
            capture_ts_utc=req.capture_ts_utc,
            skip_inference=req.skip_inference,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@live_router.websocket("/live/sessions/{session_id}/ws")
async def live_session_ws(websocket: WebSocket, session_id: str) -> None:
    mgr: LiveSessionManager = websocket.app.state.live_manager
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_text()
            payload = json.loads(msg)
            validated = LiveFrameRequest.model_validate(payload)
            frame = await run_in_threadpool(_decode_b64_frame, validated.jpeg_b64)
            res = await run_in_threadpool(
                mgr.process_frame, session_id, frame,
                capture_ts_utc=payload.get("capture_ts_utc"),
                skip_inference=bool(payload.get("skip_inference", False)),
            )
            await websocket.send_json(res)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"error": str(exc)})
            await websocket.close()
        except Exception:
            pass
    finally:
        session = await run_in_threadpool(mgr.live_store.get_session, session_id)
        if session and session["status"] == "active":
            await run_in_threadpool(mgr.stop_session, session_id)


# ---------- Replay & Export ----------
@live_router.get("/replay/timeline")
def get_replay_timeline(
    request: Request,
    camera_id: str = Query("browser_default"),
    start: str = Query(...),
    end: str = Query(...),
    tz: str = Query("UTC"),
) -> dict[str, Any]:
    live_store, _ = _stores(request)
    try:
        s_utc, e_utc = parse_time_range(start, end, tz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return build_replay_timeline(live_store, camera_id, s_utc, e_utc)


@live_router.get("/replay/tracks")
def get_replay_tracks(
    request: Request,
    camera_id: str = Query("browser_default"),
    start: str = Query(...),
    end: str = Query(...),
    tz: str = Query("UTC"),
) -> list[dict[str, Any]]:
    live_store, _ = _stores(request)
    try:
        s_utc, e_utc = parse_time_range(start, end, tz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return live_store.query_live_tracks_in_range(camera_id, s_utc, e_utc)


@live_router.get("/replay/analysis")
def get_range_analysis(request: Request, camera_id: str, start: str, end: str, tz: str = "UTC") -> dict[str, Any]:
    store, _ = _stores(request)
    try:
        start_utc, end_utc = parse_time_range(start, end, tz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return store.analyze_track_range(camera_id, start_utc, end_utc)


@live_router.get("/replay/segments/{segment_id}/video")
def stream_segment_video(segment_id: str, request: Request) -> FileResponse:
    live_store, _ = _stores(request)
    seg = live_store.get_segment(segment_id)
    if seg is None or seg["status"] != "ready":
        raise HTTPException(status_code=404, detail="Ready recording segment not found.")
    path = (live_store.media_dir / seg["storage_key"]).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail="Segment media file missing.")
    return FileResponse(path, media_type="video/mp4", filename=f"{segment_id}.mp4")


@live_router.post("/replay/exports")
def create_replay_export(req: CreateExportRequest, request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    try:
        s_utc, e_utc = parse_time_range(req.start, req.end, req.timezone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not _export_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Two exports are running. Retry after one finishes.")
    export_id = f"exp_{uuid.uuid4().hex[:12]}"
    try:
        job = live_store.create_export_job(
            export_id=export_id, camera_id=req.camera_id, start_ts_utc=s_utc,
            end_ts_utc=e_utc, timezone=req.timezone, include_overlays=req.include_overlays,
        )
        ev = threading.Event()
        with _export_lock:
            _export_cancels[export_id] = ev

        def execute_export() -> None:
            try:
                run_export_job(live_store, export_id, ev)
            finally:
                with _export_lock:
                    _export_cancels.pop(export_id, None)
                _export_slots.release()

        threading.Thread(target=execute_export, daemon=True).start()
    except Exception:
        with _export_lock:
            _export_cancels.pop(export_id, None)
        _export_slots.release()
        raise
    return job


@live_router.get("/replay/exports")
def list_replay_exports(request: Request) -> list[dict[str, Any]]:
    live_store, _ = _stores(request)
    return live_store.list_export_jobs()


@live_router.get("/replay/exports/{export_id}")
def get_replay_export(export_id: str, request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    job = live_store.get_export_job(export_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Export job not found.")
    return job


@live_router.post("/replay/exports/{export_id}/cancel")
def cancel_replay_export(export_id: str, request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    if export_id in _export_cancels:
        _export_cancels[export_id].set()
    ok = live_store.cancel_export_job(export_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Export job cannot be cancelled in its current state.")
    return {"export_id": export_id, "cancelled": True}


@live_router.get("/replay/exports/{export_id}/video")
def download_replay_export(export_id: str, request: Request) -> FileResponse:
    live_store, _ = _stores(request)
    job = live_store.get_export_job(export_id)
    if job is None or job["status"] != "completed" or not job["output_path"]:
        raise HTTPException(status_code=404, detail="Completed export video not available.")
    path = (live_store.media_dir / Path(job["output_path"])).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail="Exported MP4 file missing.")
    return FileResponse(path, media_type="video/mp4", filename=f"{export_id}.mp4")


# ---------- Retention & Audit ----------
@live_router.get("/retention")
def get_retention(request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    return live_store.get_retention()


@live_router.put("/retention")
def update_retention(req: RetentionUpdateRequest, request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    return live_store.update_retention(req.max_age_hours, req.max_storage_mb)


@live_router.post("/retention/cleanup")
def trigger_retention_cleanup(request: Request) -> dict[str, Any]:
    live_store, _ = _stores(request)
    return live_store.run_retention_cleanup()


@live_router.get("/audit")
def get_audit_events(request: Request, limit: int = Query(50, ge=1, le=200)) -> list[dict[str, Any]]:
    live_store, _ = _stores(request)
    return live_store.list_audit_events(limit=limit)


# ---------- Recorded Run Clip-Relative Replay ----------
@live_router.get("/replay/runs/{run_id}/range")
def replay_run_range(
    run_id: str,
    request: Request,
    start_sec: float = Query(0.0, ge=0.0),
    end_sec: float = Query(20.0, gt=0.0),
) -> dict[str, Any]:
    import polars as pl

    if start_sec >= end_sec:
        raise HTTPException(status_code=400, detail="start_sec must be strictly less than end_sec.")

    store = request.app.state.store
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    telemetry_dir = Path(run["telemetry_dir"]) if run.get("telemetry_dir") else None
    tracks_pq = telemetry_dir / "tracks.parquet" if telemetry_dir else None
    if tracks_pq is None or not tracks_pq.exists():
        raise HTTPException(status_code=404, detail="Telemetry tracks.parquet not available for this run.")

    df = (
        pl.scan_parquet(tracks_pq)
        .filter((pl.col("timestamp_sec") >= start_sec) & (pl.col("timestamp_sec") < end_sec))
        .filter(pl.col("is_public") & (pl.col("provenance") == "observed"))
        .collect()
    )

    if df.is_empty():
        return {
            "run_id": run_id,
            "source_filename": run.get("source_filename"),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": round((run.get("total_frames") or 0) / 10.0, 2),
            "unique_tracks": 0,
            "observations": 0,
            "classes": [],
            "tracks": [],
        }

    grouped = (
        df.group_by("track_id")
        .agg([
            pl.col("public_id").drop_nulls().first().alias("public_id"),
            pl.col("class_name").last().alias("class_name"),
            pl.col("timestamp_sec").min().alias("first_sec"),
            pl.col("timestamp_sec").max().alias("last_sec"),
            pl.len().alias("observations"),
        ])
        .sort(["observations", "track_id"], descending=[True, False])
    )
    cls_counts = (
        grouped.group_by("class_name")
        .agg(pl.len().alias("tracks"))
        .sort("tracks", descending=True)
        .to_dicts()
    )
    return {
        "run_id": run_id,
        "source_filename": run.get("source_filename"),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": round((run.get("total_frames") or 0) / 10.0, 2),
        "unique_tracks": len(grouped),
        "observations": len(df),
        "classes": [{"name": r["class_name"], "tracks": int(r["tracks"])} for r in cls_counts],
        "tracks": grouped.head(20).to_dicts(),
    }


@live_router.get("/replay/runs/{run_id}/clip")
def replay_run_clip(
    run_id: str,
    request: Request,
    start_sec: float = Query(0.0, ge=0.0),
    end_sec: float = Query(20.0, gt=0.0),
    include_overlays: bool = Query(True),
) -> FileResponse:
    if start_sec >= end_sec:
        raise HTTPException(status_code=400, detail="start_sec must be strictly less than end_sec.")

    store = request.app.state.store
    live_store, _ = _stores(request)
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")

    src_path_str = run.get("output_video_path") if include_overlays else run.get("source_path")
    if not src_path_str or not Path(src_path_str).exists():
        raise HTTPException(status_code=404, detail="Requested run video file not found.")

    out_dir = live_store.media_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_name = f"run_{run_id}_{int(start_sec * 10)}_{int(end_sec * 10)}_{'ovl' if include_overlays else 'raw'}.mp4"
    out_path = out_dir / clip_name

    if not out_path.exists():
        cap = cv2.VideoCapture(str(src_path_str))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        start_f = int(round(start_sec * fps))
        end_f = int(round(end_sec * fps))

        tmp_path = out_dir / f".tmp_{clip_name}"
        writer = None
        for codec in ("avc1", "mp4v"):
            cand = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter.fourcc(*codec), fps, (w, h))
            if cand.isOpened():
                writer = cand
                break
            cand.release()
        if writer is None:
            cap.release()
            raise HTTPException(status_code=500, detail="Failed to initialize clip VideoWriter.")

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        f_idx = start_f
        written = 0
        while f_idx < end_f:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            written += 1
            f_idx += 1
        cap.release()
        writer.release()
        if written == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=404, detail="No frames found in requested clip interval.")
        tmp_path.replace(out_path)

    return FileResponse(out_path, media_type="video/mp4", filename=clip_name)
