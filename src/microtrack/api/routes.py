"""Versioned FastAPI routes (/api/v1) for MicroTrack Vision."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from microtrack import __version__
from microtrack.api.schemas import (
    HealthResponse,
    RunCreateRequest,
    RunResponse,
    VideoUploadResponse,
)
from microtrack.config import PipelineConfig
from microtrack.detector.yolo_adapter import resolve_device
from microtrack.telemetry.heatmaps import compute_spatial_heatmaps
from microtrack.telemetry.passport import build_motion_passport
from microtrack.telemetry.storage import (
    query_frame_inspector,
    query_frame_metrics,
    query_track_events,
    query_tracks_summary,
)
from microtrack.video.ingest import probe_video

router = APIRouter(prefix="/api/v1", tags=["microtrack"])

SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
ALLOWED_PARQUET = {"detections", "tracks", "track_events", "frame_metrics", "inference_regions", "evaluation"}


def _safe_resolve_under(base_dir: Path, target: Path) -> Path:
    base = base_dir.resolve()
    res = target.resolve()
    if base not in res.parents and res != base:
        raise HTTPException(status_code=403, detail="Path access denied")
    return res


def _row_to_run_response(row: dict[str, Any]) -> RunResponse:
    return RunResponse(
        run_id=row["run_id"],
        status=row["status"],
        source_filename=row["source_filename"],
        source_sha256=row["source_sha256"],
        config_sha256=row["config_sha256"],
        weights_sha256=row["weights_sha256"],
        device=row["device"],
        hardware_info=json.loads(row["hardware_info"]) if row.get("hardware_info") else {},
        total_frames=row["total_frames"],
        processed_frames=row["processed_frames"],
        achieved_fps=row["achieved_fps"],
        wall_time_sec=row["wall_time_sec"],
        error_message=row.get("error_message"),
        created_at=row["created_at"],
        completed_at=row.get("completed_at"),
        config=json.loads(row["config_json"]) if row.get("config_json") else {},
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__, device_available=resolve_device("auto"))


@router.get("/ready", response_model=HealthResponse)
def ready(request: Request) -> HealthResponse:
    store = request.app.state.store
    store.list_runs(limit=1)
    return HealthResponse(status="ready", version=__version__, device_available=resolve_device("auto"))


@router.get("/videos/presets")
def list_preset_videos(request: Request) -> list[dict[str, Any]]:
    data_dir: Path = request.app.state.data_dir
    norm_dir = data_dir / "normalized"
    items: list[dict[str, Any]] = []
    if norm_dir.exists():
        for p in sorted(norm_dir.glob("*.mp4")):
            try:
                m = probe_video(p)
                items.append({
                    "id": p.stem,
                    "filename": p.name,
                    "path": str(p.relative_to(data_dir)),
                    "width": m.width,
                    "height": m.height,
                    "fps": m.fps,
                    "frame_count": m.frame_count,
                    "duration_sec": round(m.duration_sec, 2),
                })
            except Exception:
                continue
    return items


@router.post("/videos/upload", response_model=VideoUploadResponse)
async def upload_video(request: Request, file: UploadFile = File(...)) -> VideoUploadResponse:
    cfg: PipelineConfig = request.app.state.base_cfg
    data_dir: Path = request.app.state.data_dir
    uploads_dir = data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    raw_name = Path(file.filename or "upload.mp4").name
    clean_name = SAFE_FILENAME_RE.sub("_", raw_name)[:96] or "upload.mp4"
    video_id = uuid.uuid4().hex[:12]
    dest = _safe_resolve_under(data_dir, uploads_dir / f"{video_id}_{clean_name}")

    max_bytes = cfg.video.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 512)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Upload exceeds {cfg.video.max_upload_mb} MB limit")
                out.write(chunk)

        meta = probe_video(dest)
        if meta.duration_sec > cfg.video.max_duration_sec:
            raise HTTPException(
                status_code=400,
                detail=f"Video duration {meta.duration_sec:.1f}s exceeds {cfg.video.max_duration_sec}s limit",
            )
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid or undecodable video: {exc}") from exc

    return VideoUploadResponse(
        video_id=video_id,
        filename=clean_name,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=meta.frame_count,
        duration_sec=round(meta.duration_sec, 2),
        sha256=meta.sha256,
    )


@router.post("/runs", response_model=RunResponse)
def create_run(request: Request, body: RunCreateRequest) -> RunResponse:
    data_dir: Path = request.app.state.data_dir
    worker = request.app.state.worker
    store = request.app.state.store

    source_video: Path | None = None
    if body.video_id:
        matches = list((data_dir / "uploads").glob(f"{body.video_id}_*"))
        if matches:
            source_video = _safe_resolve_under(data_dir, matches[0])
    elif body.preset_id:
        safe_pid = SAFE_FILENAME_RE.sub("_", Path(body.preset_id).name)
        source_video = _safe_resolve_under(data_dir, data_dir / "normalized" / f"{safe_pid}.mp4")
    elif body.source_path:
        cand = Path(body.source_path)
        if not cand.is_absolute():
            # Avoid double-prepending data_dir if caller passed "data/normalized/..."
            if cand.parts and cand.parts[0] == data_dir.name:
                cand = Path(*cand.parts[1:])
            cand = data_dir / cand
        source_video = _safe_resolve_under(data_dir, cand)

    if source_video is None or not source_video.exists():
        raise HTTPException(status_code=404, detail="Source video not found")

    cfg = PipelineConfig(data_dir=data_dir, weights_dir=request.app.state.weights_dir)
    cfg.detector.model_name = body.model_name
    cfg.detector.input_size = body.input_size
    cfg.detector.weak_conf_thresh = body.weak_conf_thresh
    cfg.detector.strong_conf_thresh = body.strong_conf_thresh
    cfg.tiling.mode = body.tiling_mode
    cfg.tracker.enable_scene_motion = body.enable_scene_motion
    cfg.tracker.enable_decision_buffer = body.enable_decision_buffer
    cfg.tracker.enable_negative_evidence = body.enable_negative_evidence
    cfg.tracker.enable_budget_controller = body.enable_budget_controller
    cfg.tracker.enable_rewind_recovery = body.enable_rewind_recovery

    run_id = uuid.uuid4().hex[:12]
    worker.submit(
        run_id=run_id,
        source_video=source_video,
        cfg=cfg,
        max_frames=body.max_frames,
        show_debug_overlays=body.show_debug_overlays,
    )
    row = store.get_run(run_id)
    assert row is not None
    return _row_to_run_response(row)


@router.get("/runs", response_model=list[RunResponse])
def list_runs(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)) -> list[RunResponse]:
    rows = request.app.state.store.list_runs(limit=limit, offset=offset)
    return [_row_to_run_response(r) for r in rows]


@router.get("/runs/{run_id}", response_model=RunResponse)
def get_run(request: Request, run_id: str) -> RunResponse:
    row = request.app.state.store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail="Run not found")
    return _row_to_run_response(row)


@router.post("/runs/{run_id}/cancel")
def cancel_run(request: Request, run_id: str) -> dict[str, Any]:
    ok = request.app.state.worker.cancel(run_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Run not found or not cancellable")
    return {"run_id": run_id, "cancelled": True}


@router.delete("/runs/{run_id}")
def delete_run(request: Request, run_id: str) -> dict[str, Any]:
    store = request.app.state.store
    data_dir: Path = request.app.state.data_dir
    row = store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail="Run not found")
    if row["status"] in ("queued", "running"):
        request.app.state.worker.cancel(run_id)
    run_dir = data_dir / "runs" / run_id
    if run_dir.exists():
        _safe_resolve_under(data_dir, run_dir)
        shutil.rmtree(run_dir, ignore_errors=True)
    store.delete_run(run_id)
    return {"run_id": run_id, "deleted": True}


@router.get("/runs/{run_id}/events/stream")
async def stream_run_progress(request: Request, run_id: str) -> StreamingResponse:
    store = request.app.state.store
    if not store.get_run(run_id):
        raise HTTPException(status_code=404, detail="Run not found")

    async def event_gen():
        while True:
            if await request.is_disconnected():
                break
            row = store.get_run(run_id)
            if not row:
                break
            payload = {
                "run_id": row["run_id"],
                "status": row["status"],
                "processed_frames": row["processed_frames"],
                "total_frames": row["total_frames"],
                "achieved_fps": row["achieved_fps"],
                "error_message": row.get("error_message"),
            }
            yield f"data: {json.dumps(payload)}\n\n"
            if row["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _get_telemetry_dir(request: Request, run_id: str) -> Path:
    row = request.app.state.store.get_run(run_id)
    if not row or not row.get("telemetry_dir"):
        raise HTTPException(status_code=404, detail="Run telemetry not found")
    return Path(row["telemetry_dir"])


@router.get("/runs/{run_id}/metrics/frames")
def get_frame_metrics(request: Request, run_id: str) -> list[dict[str, Any]]:
    return query_frame_metrics(_get_telemetry_dir(request, run_id))


@router.get("/runs/{run_id}/tracks")
def get_tracks(request: Request, run_id: str) -> list[dict[str, Any]]:
    return query_tracks_summary(_get_telemetry_dir(request, run_id))


@router.get("/runs/{run_id}/tracks/{track_id}/passport")
def get_track_passport(request: Request, run_id: str, track_id: int) -> dict[str, Any]:
    passport = build_motion_passport(_get_telemetry_dir(request, run_id), track_id)
    if passport is None:
        raise HTTPException(status_code=404, detail="Track passport not found")
    return passport


@router.get("/runs/{run_id}/frames/{frame_idx}")
def get_frame_inspector(request: Request, run_id: str, frame_idx: int) -> dict[str, Any]:
    return query_frame_inspector(_get_telemetry_dir(request, run_id), frame_idx)


@router.get("/runs/{run_id}/track-events")
def get_track_events(
    request: Request,
    run_id: str,
    track_id: int | None = None,
    limit: int = Query(300, ge=1, le=2000),
) -> list[dict[str, Any]]:
    return query_track_events(_get_telemetry_dir(request, run_id), track_id=track_id, limit=limit)


@router.get("/runs/{run_id}/heatmaps")
def get_heatmaps(request: Request, run_id: str) -> dict[str, Any]:
    return compute_spatial_heatmaps(_get_telemetry_dir(request, run_id))


@router.get("/runs/{run_id}/artifacts/annotated.mp4")
def get_annotated_video(request: Request, run_id: str) -> FileResponse:
    row = request.app.state.store.get_run(run_id)
    if not row or not row.get("output_video_path"):
        raise HTTPException(status_code=404, detail="Annotated video not available")
    path = _safe_resolve_under(request.app.state.data_dir, Path(row["output_video_path"]))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Annotated video file missing")
    return FileResponse(path, media_type="video/mp4", filename=f"{run_id}_annotated.mp4")


@router.get("/runs/{run_id}/artifacts/source.mp4")
def get_source_video(request: Request, run_id: str) -> FileResponse:
    row = request.app.state.store.get_run(run_id)
    if not row or not row.get("source_path"):
        raise HTTPException(status_code=404, detail="Source video not available")
    path = _safe_resolve_under(request.app.state.data_dir, Path(row["source_path"]))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source video file missing")
    return FileResponse(path, media_type="video/mp4", filename=row["source_filename"])


@router.get("/runs/{run_id}/artifacts/telemetry/{table}.parquet")
def download_parquet(request: Request, run_id: str, table: str) -> FileResponse:
    if table not in ALLOWED_PARQUET:
        raise HTTPException(status_code=400, detail="Unsupported telemetry table")
    tdir = _get_telemetry_dir(request, run_id)
    path = _safe_resolve_under(request.app.state.data_dir, tdir / f"{table}.parquet")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Telemetry file not found")
    return FileResponse(path, media_type="application/octet-stream", filename=f"{run_id}_{table}.parquet")
