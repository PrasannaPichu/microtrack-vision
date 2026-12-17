"""Temporal Evidence Accumulator (P1) and Identity Decision Buffer (P1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from microtrack.detector.base import Detection


@dataclass
class WeakCandidate:
    """A weak detection candidate tracked over a bounded window before promotion."""

    cand_id: int
    class_id: int
    class_name: str
    last_det: Detection
    last_frame: int
    positions: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=10))
    confidences: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    evidence_score: float = 0.0
    hits: int = 1


class TemporalEvidenceAccumulator:
    """Accumulates weak coherent detections over a bounded window (P1).

    Note: evidence_score is an uncalibrated heuristic accumulation, not a probability.
    """

    def __init__(
        self,
        weak_thresh: float = 0.10,
        strong_thresh: float = 0.50,
        max_age_frames: int = 4,
        promote_hits: int = 3,
        max_dist_px: float = 35.0,
    ) -> None:
        self.weak_thresh = weak_thresh
        self.strong_thresh = strong_thresh
        self.max_age_frames = max_age_frames
        self.promote_hits = promote_hits
        self.max_dist_px = max_dist_px
        self._candidates: list[WeakCandidate] = []
        self._next_id = 1

    def filter_and_accumulate(
        self,
        detections: list[Detection],
        frame_idx: int,
    ) -> tuple[list[Detection], list[Detection]]:
        """Separate strong detections from weak detections, accumulate weak ones,
        and return (accepted_detections, remaining_weak_detections).
        """
        strong: list[Detection] = []
        weak: list[Detection] = []
        for det in detections:
            if det.confidence >= self.strong_thresh:
                strong.append(det)
            elif det.confidence >= self.weak_thresh:
                weak.append(det)

        # Expire stale weak candidates
        self._candidates = [
            c for c in self._candidates if (frame_idx - c.last_frame) <= self.max_age_frames
        ]

        promoted: list[Detection] = []
        unmatched_weak: list[Detection] = []

        for det in weak:
            best_cand: WeakCandidate | None = None
            best_dist = self.max_dist_px
            for cand in self._candidates:
                if cand.class_id != det.class_id:
                    continue
                px, py = cand.positions[-1]
                dist = float(np.hypot(det.cx - px, det.cy - py))
                if dist <= best_dist:
                    best_dist = dist
                    best_cand = cand

            if best_cand is not None:
                best_cand.last_det = det
                best_cand.last_frame = frame_idx
                best_cand.positions.append((det.cx, det.cy))
                best_cand.confidences.append(det.confidence)
                best_cand.hits += 1
                # Accumulate heuristic evidence from hits + spatial coherence + confidence
                disp = float(
                    np.hypot(
                        best_cand.positions[-1][0] - best_cand.positions[0][0],
                        best_cand.positions[-1][1] - best_cand.positions[0][1],
                    )
                )
                best_cand.evidence_score = float(
                    min(1.0, 0.25 * best_cand.hits + 0.3 * float(np.mean(best_cand.confidences)) + 0.01 * disp)
                )
                if best_cand.hits >= self.promote_hits and disp >= 4.0:
                    promoted.append(
                        Detection(
                            x1=det.x1,
                            y1=det.y1,
                            x2=det.x2,
                            y2=det.y2,
                            confidence=max(det.confidence, self.strong_thresh * 0.9),
                            class_id=det.class_id,
                            class_name=det.class_name,
                            source_pass=f"{det.source_pass}_accumulated",
                            tile_id=det.tile_id,
                        )
                    )
                    self._candidates.remove(best_cand)
                else:
                    unmatched_weak.append(det)
            else:
                cand = WeakCandidate(
                    cand_id=self._next_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    last_det=det,
                    last_frame=frame_idx,
                    evidence_score=det.confidence,
                )
                cand.positions.append((det.cx, det.cy))
                cand.confidences.append(det.confidence)
                self._candidates.append(cand)
                self._next_id += 1
                unmatched_weak.append(det)

        return strong + promoted, unmatched_weak


@dataclass
class AmbiguousDecision:
    frame_idx: int
    track_id: int
    primary_det: Detection
    margin: float
    resolved: bool = False
    resolution_reason: str = "pending_lookahead"


class IdentityDecisionBuffer:
    """Detects near-tied assignments and resolves them using 2-3 frame look-ahead (P1)."""

    def __init__(self, lookahead_frames: int = 2) -> None:
        self.lookahead_frames = lookahead_frames
        self.pending: list[AmbiguousDecision] = []
        self.resolved_log: list[AmbiguousDecision] = []

    def register(self, frame_idx: int, track_id: int, det: Detection, margin: float) -> None:
        self.pending.append(
            AmbiguousDecision(
                frame_idx=frame_idx,
                track_id=track_id,
                primary_det=det,
                margin=margin,
            )
        )

    def resolve_with_tracks(self, current_frame: int, track_velocities: dict[int, tuple[float, float]]) -> list[AmbiguousDecision]:
        """Resolve buffered ambiguous decisions once lookahead window elapses."""
        still_pending: list[AmbiguousDecision] = []
        newly_resolved: list[AmbiguousDecision] = []

        for item in self.pending:
            if (current_frame - item.frame_idx) >= self.lookahead_frames:
                if item.track_id in track_velocities:
                    vx, vy = track_velocities[item.track_id]
                    speed = float(np.hypot(vx, vy))
                    item.resolved = True
                    item.resolution_reason = f"confirmed_by_lookahead_continuity(speed={speed:.1f})"
                else:
                    item.resolved = False
                    item.resolution_reason = "abstained_track_lost_in_lookahead"
                self.resolved_log.append(item)
                newly_resolved.append(item)
            else:
                still_pending.append(item)

        self.pending = still_pending
        return newly_resolved
