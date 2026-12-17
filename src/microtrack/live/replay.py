"""Time-range Replay timeline builder and cancellable keyframe-accurate MP4 export."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import imageio_ffmpeg
import numpy as np

from microtrack.telemetry.live_store import LiveReplayStore
from microtrack.video.ingest import letterbox_frame


def parse_time_range(start_str: str, end_str: str, tz_name: str = "UTC") -> tuple[str, str]:
    """Parse [start, end) in `tz_name` and return UTC ISO-8601 strings."""
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone '{tz_name}'.") from exc

    try:
        s_dt = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
        e_dt = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid ISO datetime format for start or end.") from exc

    def localize(value: datetime) -> datetime:
        if value.tzinfo is not None:
            return value
        candidates = {
            candidate.astimezone(UTC)
            for fold in (0, 1)
            if (candidate := value.replace(tzinfo=tz, fold=fold))
            .astimezone(UTC).astimezone(tz).replace(tzinfo=None) == value
        }
        if len(candidates) != 1:
            raise ValueError("Local time is ambiguous or does not exist. Use an explicit UTC offset.")
        return candidates.pop()

    s_dt, e_dt = localize(s_dt), localize(e_dt)

    s_utc = s_dt.astimezone(UTC)
    e_utc = e_dt.astimezone(UTC)

    if s_utc >= e_utc:
        raise ValueError("Time range must satisfy start < end under [start, end) convention.")
    if (e_utc - s_utc) > timedelta(hours=24):
        raise ValueError("Requested time range exceeds maximum 24-hour export/replay window.")

    return s_utc.isoformat(), e_utc.isoformat()


def build_replay_timeline(live_store: LiveReplayStore, camera_id: str, start_utc: str, end_utc: str) -> dict[str, Any]:
    """Query overlapping segments and construct a gap-aware seekable timeline."""
    segs = live_store.query_overlapping_segments(camera_id, start_utc, end_utc, include_incomplete=True)
    ready_segs = []
    gaps: list[dict[str, str]] = []

    cursor = start_utc
    for seg in segs:
        if seg["status"] != "ready":
            gaps.append({
                "start_ts_utc": max(start_utc, seg["start_ts_utc"]),
                "end_ts_utc": min(end_utc, seg["end_ts_utc"]),
                "reason": f"segment_{seg['status']}",
            })
            continue

        if seg["start_ts_utc"] > cursor:
            gaps.append({
                "start_ts_utc": cursor,
                "end_ts_utc": min(end_utc, seg["start_ts_utc"]),
                "reason": "no_recorded_footage",
            })
        ready_segs.append(seg)
        if seg["end_ts_utc"] > cursor:
            cursor = seg["end_ts_utc"]

    if cursor < end_utc:
        gaps.append({
            "start_ts_utc": cursor,
            "end_ts_utc": end_utc,
            "reason": "no_recorded_footage",
        })

    tracks = live_store.query_live_tracks_in_range(camera_id, start_utc, end_utc, limit=15000)
    return {
        "camera_id": camera_id,
        "requested_start_utc": start_utc,
        "requested_end_utc": end_utc,
        "segments": ready_segs,
        "gaps": gaps,
        "track_observations_count": len(tracks),
        "available_frames": sum(int(s["frame_count"]) for s in ready_segs),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_export_job(live_store: LiveReplayStore, export_id: str, cancel_event: threading.Event) -> None:
    """Execute keyframe/frame-accurate [start, end) MP4 export with optional recorded overlays."""
    job = live_store.get_export_job(export_id)
    if job is None:
        return

    if cancel_event.is_set() or job["status"] == "cancelled":
        return
    live_store.update_export_job(export_id, status="running", progress=0.05)
    try:
        timeline = build_replay_timeline(live_store, job["camera_id"], job["start_ts_utc"], job["end_ts_utc"])
        segs = timeline["segments"]
        if not segs:
            live_store.update_export_job(
                export_id,
                status="failed",
                gaps_json=json.dumps(timeline["gaps"]),
                error_message="No ready recorded segments overlap the requested time range.",
            )
            return

        include_overlays = bool(job["include_overlays"])

        out_dir = live_store.media_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = out_dir / f"{export_id}.tmp.mp4"
        final_out = out_dir / f"{export_id}.mp4"

        writer = None
        w, h = 0, 0
        written_frames = 0
        actual_start: str | None = None
        actual_end: str | None = None

        req_s_dt = datetime.fromisoformat(job["start_ts_utc"])
        req_e_dt = datetime.fromisoformat(job["end_ts_utc"])

        for s_idx, seg in enumerate(segs):
            if cancel_event.is_set() or (live_store.get_export_job(export_id) or {}).get("status") == "cancelled":
                if writer is not None:
                    writer.close()
                tmp_out.unlink(missing_ok=True)
                live_store.update_export_job(export_id, status="cancelled")
                return

            seg_path = live_store.media_dir / seg["storage_key"]
            if not seg_path.is_file():
                raise ValueError("Recording segment is missing. Refresh the replay timeline.")

            cap = cv2.VideoCapture(str(seg_path))
            if not cap.isOpened():
                cap.release()
                raise ValueError("Recording segment could not be decoded.")

            n_seg = max(1, int(seg["frame_count"]))

            if writer is None:
                w, h = int(seg["width"]), int(seg["height"])
                fps = float(seg["fps"] or 10.0)
                writer = imageio_ffmpeg.write_frames(
                    str(tmp_out), (w, h), fps=fps, codec="libx264",
                    pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                    macro_block_size=1, output_params=["-movflags", "+faststart"],
                )
                writer.send(None)

            indexed_frames = live_store.segment_capture_frames(seg["segment_id"])
            exact_tracks = live_store.segment_tracks(seg["session_id"], seg["segment_id"]) if include_overlays else {}
            if len(indexed_frames) != n_seg:
                cap.release()
                raise ValueError("This recording has no complete frame index. Record a new session for accurate replay.")
            f_local = 0
            while True:
                if cancel_event.is_set():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                indexed_frame = indexed_frames.get(f_local)
                if indexed_frame is None:
                    cap.release()
                    raise ValueError("Recording frame count differs from its frame index.")
                frame_idx, capture_ts = indexed_frame
                est_dt = datetime.fromisoformat(capture_ts)
                if req_s_dt <= est_dt < req_e_dt and writer is not None:
                    est_iso = est_dt.isoformat()
                    if actual_start is None:
                        actual_start = est_iso
                    actual_end = est_iso

                    if include_overlays:
                        matched_trks = exact_tracks.get(frame_idx, [])

                        for t in matched_trks:
                            x1, y1, x2, y2 = int(t["x1"]), int(t["y1"]), int(t["x2"]), int(t["y2"])
                            pid = t["public_id"] or t["track_id"]
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (166, 184, 20), 2, cv2.LINE_AA)
                            cv2.putText(
                                frame,
                                f"ID {pid} {t['class_name']}",
                                (x1, max(14, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (166, 184, 20),
                                1,
                                cv2.LINE_AA,
                            )
                        cv2.putText(
                            frame,
                            f"Replay {est_dt.strftime('%H:%M:%S')} UTC | Visible:{len(matched_trks)}",
                            (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (230, 245, 245),
                            1,
                            cv2.LINE_AA,
                        )
                    writer.send(np.ascontiguousarray(letterbox_frame(frame, w, h)))
                    written_frames += 1
                f_local += 1
            cap.release()
            live_store.update_export_job(export_id, progress=min(0.95, (s_idx + 1) / len(segs)))

        if writer is not None:
            writer.close()

        if cancel_event.is_set():
            tmp_out.unlink(missing_ok=True)
            live_store.update_export_job(export_id, status="cancelled")
            return

        if written_frames == 0 or not tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
            live_store.update_export_job(
                export_id,
                status="failed",
                gaps_json=json.dumps(timeline["gaps"]),
                error_message="No frames fell within [start, end).",
            )
            return

        tmp_out.replace(final_out)
        digest = _sha256_file(final_out)
        size = final_out.stat().st_size
        completed = live_store.update_export_job(
            export_id,
            status="completed",
            progress=1.0,
            actual_start_ts_utc=actual_start,
            actual_end_ts_utc=actual_end,
            gaps_json=json.dumps(timeline["gaps"]),
            output_path=str(Path("exports") / f"{export_id}.mp4"),
            checksum_sha256=digest,
            byte_size=size,
        )
        if not completed:
            final_out.unlink(missing_ok=True)
            return
        live_store.log_audit("replay_export_completed", export_id, {"frames": written_frames, "bytes": size})
    except Exception as exc:
        if "writer" in locals() and writer is not None:
            writer.close()
        if "tmp_out" in locals():
            tmp_out.unlink(missing_ok=True)
        live_store.update_export_job(export_id, status="failed", error_message=str(exc))
