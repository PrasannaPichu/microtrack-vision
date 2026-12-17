"""Selective Time-Rewind Recovery (P2) — offline retrospective pixel verification."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from microtrack.detector.base import Detection, DetectorAdapter


@dataclass(slots=True)
class RewindRecoveredObservation:
    frame_idx: int
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    provenance: str = "verified_recovered"


class SelectiveTimeRewind:
    """Buffers recent frames and retrospectively verifies missed detections from actual pixels."""

    def __init__(self, buffer_size: int = 12, crop_pad: int = 48, min_conf: float = 0.15) -> None:
        self.buffer_size = buffer_size
        self.crop_pad = crop_pad
        self.min_conf = min_conf
        self._frames: deque[tuple[int, np.ndarray]] = deque(maxlen=buffer_size)

    def push_frame(self, frame_idx: int, frame_bgr: np.ndarray) -> None:
        self._frames.append((frame_idx, frame_bgr.copy()))

    def recover_gap(
        self,
        track_id: int,
        class_id: int,
        start_frame: int,
        start_box: tuple[float, float, float, float],
        end_frame: int,
        end_box: tuple[float, float, float, float],
        detector: DetectorAdapter,
        imgsz: int = 320,
    ) -> list[RewindRecoveredObservation]:
        """Inspect buffered frames strictly between start_frame and end_frame using real pixels."""
        if end_frame - start_frame <= 1:
            return []

        recovered: list[RewindRecoveredObservation] = []
        frame_map = {idx: img for idx, img in self._frames}

        for fidx in range(start_frame + 1, end_frame):
            if fidx not in frame_map:
                continue
            img = frame_map[fidx]
            h, w = img.shape[:2]
            alpha = (fidx - start_frame) / float(end_frame - start_frame)
            interp = [
                start_box[k] * (1.0 - alpha) + end_box[k] * alpha
                for k in range(4)
            ]
            cx1 = max(0, int(interp[0]) - self.crop_pad)
            cy1 = max(0, int(interp[1]) - self.crop_pad)
            cx2 = min(w, int(interp[2]) + self.crop_pad)
            cy2 = min(h, int(interp[3]) + self.crop_pad)
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                continue

            crop = img[cy1:cy2, cx1:cx2]
            dets: list[Detection] = detector.detect(
                crop,
                conf_thresh=self.min_conf,
                imgsz=imgsz,
                source_pass="rewind",
            )
            best_det: Detection | None = None
            best_dist = 1e9
            icx = 0.5 * (interp[0] + interp[2])
            icy = 0.5 * (interp[1] + interp[3])
            for d in dets:
                if d.class_id != class_id:
                    continue
                fx1, fy1, fx2, fy2 = d.x1 + cx1, d.y1 + cy1, d.x2 + cx1, d.y2 + cy1
                dcx, dcy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)
                dist = float(np.hypot(dcx - icx, dcy - icy))
                if dist < 40.0 and dist < best_dist:
                    best_dist = dist
                    best_det = Detection(
                        x1=fx1,
                        y1=fy1,
                        x2=fx2,
                        y2=fy2,
                        confidence=d.confidence,
                        class_id=d.class_id,
                        class_name=d.class_name,
                        source_pass="rewind",
                    )

            if best_det is not None:
                recovered.append(
                    RewindRecoveredObservation(
                        frame_idx=fidx,
                        track_id=track_id,
                        bbox_xyxy=(best_det.x1, best_det.y1, best_det.x2, best_det.y2),
                        confidence=best_det.confidence,
                    )
                )

        return recovered
