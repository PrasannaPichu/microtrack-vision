"""Video validation, metadata inspection, and 1280x720 @ 10 FPS normalization."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


@dataclass(slots=True)
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    sha256: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_video(path: Path) -> VideoMetadata:
    """Validate video by real OpenCV decoding and return metadata."""
    if not path.exists() or not path.is_file():
        raise ValueError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Unable to decode video file: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Verify at least the first frame actually decodes
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(f"Video stream contains no decodable frames: {path}")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        # If reported_count is missing/unreliable (common in WebM), count frames directly
        if reported_count <= 0 or fps <= 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            count = 0
            last_pts_ms = 0.0
            while True:
                ok_f, _ = cap.read()
                if not ok_f:
                    break
                pts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if pts > last_pts_ms:
                    last_pts_ms = pts
                count += 1
            reported_count = count
            if fps <= 0 and last_pts_ms > 0:
                fps = (count - 1) / (last_pts_ms / 1000.0) if count > 1 else 10.0

        duration_sec = reported_count / fps if fps > 0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=reported_count,
        duration_sec=duration_sec,
        sha256=sha256_file(path),
    )


def letterbox_frame(frame_bgr: np.ndarray, target_w: int = 1280, target_h: int = 720) -> np.ndarray:
    """Resize preserving aspect ratio with black letterbox padding to target_w x target_h."""
    h, w = frame_bgr.shape[:2]
    if w == target_w and h == target_h:
        return frame_bgr

    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def iter_normalized_frames(
    path: Path,
    target_w: int = 1280,
    target_h: int = 720,
    target_fps: float = 10.0,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (out_frame_idx, timestamp_sec, frame_bgr) sampled at target_fps without faking frames.

    Reads every decoded frame in order and selects the nearest frame for each
    target 1/target_fps timestamp bucket (monotonic, no interpolation/duplication).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if src_fps <= 0:
            src_fps = target_fps

        step_sec = 1.0 / target_fps
        next_target_sec = 0.0
        out_idx = 0
        src_idx = 0
        prev_pts_sec = -1.0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            pts_sec = pts_ms / 1000.0 if pts_ms > 0 else (src_idx / src_fps)
            if pts_sec <= prev_pts_sec:
                pts_sec = src_idx / src_fps
            prev_pts_sec = pts_sec

            if pts_sec + 1e-6 >= next_target_sec:
                norm = letterbox_frame(frame, target_w=target_w, target_h=target_h)
                yield out_idx, out_idx * step_sec, norm
                out_idx += 1
                next_target_sec = out_idx * step_sec
                if max_frames is not None and out_idx >= max_frames:
                    break

            src_idx += 1
    finally:
        cap.release()


def normalize_video_to_mp4(
    src_path: Path,
    dst_path: Path,
    target_w: int = 1280,
    target_h: int = 720,
    target_fps: float = 10.0,
    max_frames: int | None = None,
) -> VideoMetadata:
    """Normalize a source video to 1280x720 @ 10 FPS H.264 MP4 without faking frames."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".tmp.mp4")

    writer = imageio_ffmpeg.write_frames(
        str(tmp_path),
        size=(target_w, target_h),
        fps=target_fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart", "-crf", "20"],
    )
    writer.send(None)
    count = 0
    try:
        for _idx, _ts, frame_bgr in iter_normalized_frames(
            src_path, target_w=target_w, target_h=target_h, target_fps=target_fps, max_frames=max_frames
        ):
            writer.send(np.ascontiguousarray(frame_bgr))
            count += 1
    finally:
        writer.close()

    if count == 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Normalization produced 0 frames from {src_path}")

    tmp_path.replace(dst_path)
    return probe_video(dst_path)
