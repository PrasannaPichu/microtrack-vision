"""Annotated MP4 video renderer using H.264 (imageio-ffmpeg) with atomic finalization."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from microtrack.tracker.lifecycle import IdentityState, TrackRecord
from microtrack.tracker.motion_state import MotionState

# Distinct high-contrast palette in BGR
PALETTE_BGR = [
    (212, 245, 0),    # luminous teal/cyan
    (255, 190, 60),   # sky blue
    (120, 230, 120),  # mint green
    (180, 130, 255),  # coral pink
    (90, 215, 255),   # warm amber
    (255, 160, 190),  # lavender
]


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    return PALETTE_BGR[track_id % len(PALETTE_BGR)]


class AnnotatedVideoWriter:
    """Writes browser-compatible H.264 MP4 annotated frames atomically."""

    def __init__(
        self,
        output_path: Path,
        width: int = 1280,
        height: int = 720,
        fps: float = 10.0,
        show_debug_overlays: bool = False,
    ) -> None:
        self.output_path = output_path
        self.tmp_path = output_path.with_suffix(".tmp.mp4")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.show_debug_overlays = show_debug_overlays
        self._writer = imageio_ffmpeg.write_frames(
            str(self.tmp_path),
            size=(width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            output_params=["-movflags", "+faststart", "-crf", "21"],
        )
        self._writer.send(None)
        self._closed = False

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        active_tracks: list[TrackRecord],
        public_tracks: list[TrackRecord],
    ) -> None:
        canvas = frame_bgr.copy()

        # Draw public moving tracks
        visible_tracks = [
            track for track in public_tracks
            if self.show_debug_overlays
            or (track.missed_frames == 0 and track.motion.state == MotionState.MOVING)
        ]
        for trk in visible_tracks:
            pid = trk.public_id or trk.track_id
            color = _color_for_id(pid)
            x1, y1, x2, y2 = [int(round(v)) for v in trk.current_xyxy()]
            is_predicted_only = trk.missed_frames > 0

            if is_predicted_only:
                # Never render predicted-only boxes as observed detections: draw amber with a PRED tag
                pred_color = (60, 180, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), pred_color, 1, cv2.LINE_AA)
                label = f"ID {pid} {trk.class_name} [PRED]"
                cv2.putText(
                    canvas,
                    label,
                    (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    pred_color,
                    1,
                    cv2.LINE_AA,
                )
            else:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                # Motion trail (last 12 points)
                pts = [(int(round(px)), int(round(py))) for px, py in list(trk.motion.positions)[-12:]]
                for i in range(1, len(pts)):
                    cv2.line(canvas, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

                label = f"ID {pid} {trk.class_name} {trk.last_confidence:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ly1 = max(0, y1 - th - 6)
                cv2.rectangle(canvas, (x1, ly1), (x1 + tw + 6, ly1 + th + 6), (18, 22, 28), -1)
                cv2.putText(
                    canvas,
                    label,
                    (x1 + 3, ly1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        # Optional debug overlay for suppressed stationary or tentative tracks
        if self.show_debug_overlays:
            public_ids = {t.track_id for t in public_tracks}
            for trk in active_tracks:
                if trk.track_id in public_ids:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in trk.current_xyxy()]
                if trk.motion.state == MotionState.STATIONARY:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 115, 125), 1)
                    cv2.putText(
                        canvas,
                        f"STAT #{trk.track_id}",
                        (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (140, 145, 155),
                        1,
                    )
                elif trk.identity_state == IdentityState.TENTATIVE:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 150, 90), 1)

        # Subtle HUD bar
        hud = f"MicroTrack Vision | F:{frame_idx:04d} | T:{timestamp_sec:05.1f}s | Visible:{len(visible_tracks)}"
        cv2.rectangle(canvas, (10, 10), (470, 36), (12, 16, 22), -1)
        cv2.putText(canvas, hud, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 240, 245), 1, cv2.LINE_AA)

        self._writer.send(np.ascontiguousarray(canvas))

    def close(self) -> Path:
        if not self._closed:
            self._writer.close()
            self._closed = True
            self.tmp_path.replace(self.output_path)
        return self.output_path
