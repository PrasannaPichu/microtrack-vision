"""Identity lifecycle, Occlusion Memory (P0), Negative Evidence (P1), and Track Health (P1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from microtrack.config import TrackerConfig
from microtrack.detector.base import Detection
from microtrack.tracker.kalman import KalmanState
from microtrack.tracker.motion_state import MotionState, MotionTracker


class IdentityState(StrEnum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    RECOVERED = "recovered"
    TERMINATED = "terminated"


@dataclass
class TrackRecord:
    """Complete state for a single tracked vehicle."""

    track_id: int
    class_id: int
    class_name: str
    kalman: KalmanState
    motion: MotionTracker
    created_frame: int
    last_observed_frame: int
    identity_state: IdentityState = IdentityState.TENTATIVE
    hits: int = 1
    missed_frames: int = 0
    total_occlusions: int = 0
    total_recoveries: int = 0
    last_confidence: float = 0.0
    last_source_pass: str = "full_frame"
    is_public: bool = False
    public_id: int | None = None
    health_score: float = 0.5
    negative_evidence: float = 0.0
    last_event_reason: str = "created"
    history_frames: list[int] = field(default_factory=list)
    history_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    history_provenance: list[str] = field(default_factory=list)  # observed | predicted | recovered

    def current_xyxy(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = (
            float(self.kalman.mean[0]),
            float(self.kalman.mean[1]),
            max(1.0, float(self.kalman.mean[2])),
            max(1.0, float(self.kalman.mean[3])),
        )
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    def near_frame_border(self, frame_wh: tuple[int, int], margin: float = 16.0) -> bool:
        x1, y1, x2, y2 = self.current_xyxy()
        fw, fh = frame_wh
        return x1 <= margin or y1 <= margin or x2 >= (fw - margin) or y2 >= (fh - margin)


def compute_track_health(
    track: TrackRecord,
    assoc_cost: float | None = None,
    det_conf: float | None = None,
) -> float:
    """Compute documented heuristic track health in [0, 1] (not a calibrated probability)."""
    # 1. Hit stability
    hit_term = min(1.0, track.hits / 6.0)
    # 2. Missed penalty
    miss_term = max(0.0, 1.0 - (track.missed_frames / max(1, track.motion.cfg.occlusion_buffer)))
    # 3. Covariance trace penalty (normalized)
    pos_var = float(track.kalman.cov[0, 0] + track.kalman.cov[1, 1])
    cov_term = float(np.exp(-pos_var / 400.0))
    # 4. Association cost & confidence
    cost_term = 1.0 - min(1.0, assoc_cost) if assoc_cost is not None else 0.65
    conf_term = det_conf if det_conf is not None else track.last_confidence
    # 5. Negative evidence decay
    neg_term = max(0.0, 1.0 - track.negative_evidence)

    health = (
        0.25 * hit_term
        + 0.25 * miss_term
        + 0.15 * cov_term
        + 0.15 * cost_term
        + 0.10 * conf_term
        + 0.10 * neg_term
    )
    return float(np.clip(health, 0.0, 1.0))


def classify_missing_observation(
    track: TrackRecord,
    active_tracks: list[TrackRecord],
    frame_wh: tuple[int, int],
    cfg: TrackerConfig,
) -> tuple[str, float]:
    """Negative Evidence Engine (P1): distinguish visible-road absence from occlusion/exit.

    Returns (reason, evidence_decay_increment).
    """
    if track.near_frame_border(frame_wh, margin=18.0):
        return "fov_exit_boundary", 0.55

    # Check if another track's box overlaps or is very close (occlusion likely)
    tx1, ty1, tx2, ty2 = track.current_xyxy()
    for other in active_tracks:
        if other.track_id == track.track_id or other.missed_frames > 0:
            continue
        ox1, oy1, ox2, oy2 = other.current_xyxy()
        ix1 = max(tx1, ox1)
        iy1 = max(ty1, oy1)
        ix2 = min(tx2, ox2)
        iy2 = min(ty2, oy2)
        if ix2 > ix1 and iy2 > iy1:
            return f"occluded_by_track_{other.track_id}", 0.10

    # Moving away in clear road without overlap
    if track.last_confidence < cfg.class_mismatch_penalty:  # weak last observation
        return "weak_detector_miss", 0.14

    return "visible_road_absence", 0.16


def update_track_on_match(
    track: TrackRecord,
    det: Detection,
    frame_idx: int,
    assoc_cost: float,
    cfg: TrackerConfig,
    next_public_id_fn,
) -> tuple[str, str]:
    """Advance track lifecycle when matched with a detection. Returns (event_type, reason)."""
    was_lost = track.identity_state == IdentityState.LOST
    track.hits += 1
    track.missed_frames = 0
    track.negative_evidence = max(0.0, track.negative_evidence - 0.35)
    track.last_observed_frame = frame_idx
    track.last_confidence = det.confidence
    track.last_source_pass = det.source_pass

    # Class smoothing: only switch class on strong confidence
    if det.class_id != track.class_id and det.confidence >= 0.65:
        track.class_id = det.class_id
        track.class_name = det.class_name

    event_type = "matched"
    reason = f"cost={assoc_cost:.3f}"

    if track.identity_state == IdentityState.TENTATIVE:
        if track.hits >= cfg.confirm_obs and track.motion.state == MotionState.MOVING:
            track.identity_state = IdentityState.CONFIRMED
            event_type = "confirmed"
            reason = f"hits={track.hits}_and_moving"
        elif track.hits >= cfg.confirm_obs and track.motion.state == MotionState.STATIONARY:
            # Confirmed internally as stationary, stays suppressed from public moving IDs
            track.identity_state = IdentityState.CONFIRMED
            event_type = "confirmed_stationary_suppressed"
            reason = "stationary_vehicle_suppressed"
    elif was_lost:
        track.identity_state = IdentityState.RECOVERED
        track.total_recoveries += 1
        event_type = "recovered"
        reason = f"reacquired_after_{track.missed_frames}f"
    elif track.identity_state == IdentityState.RECOVERED:
        track.identity_state = IdentityState.CONFIRMED
        event_type = "reconfirmed"
        reason = "post_recovery_observation"

    # Public promotion gate: only confirmed/recovered moving (or temporarily stopped) tracks
    # with at least 2 observed moving frames
    if (
        not track.is_public
        and track.identity_state in (IdentityState.CONFIRMED, IdentityState.RECOVERED)
        and track.motion.state in (MotionState.MOVING, MotionState.TEMP_STOPPED)
        and track.motion.moving_frames >= 2
    ):
        track.is_public = True
        track.public_id = next_public_id_fn()
        event_type = "promoted_public"
        reason = f"public_id={track.public_id}"

    track.health_score = compute_track_health(track, assoc_cost=assoc_cost, det_conf=det.confidence)
    track.last_event_reason = reason
    track.history_frames.append(frame_idx)
    track.history_boxes.append((det.x1, det.y1, det.x2, det.y2))
    track.history_provenance.append("observed")
    return event_type, reason


def update_track_on_miss(
    track: TrackRecord,
    active_tracks: list[TrackRecord],
    frame_idx: int,
    frame_wh: tuple[int, int],
    cfg: TrackerConfig,
) -> tuple[str, str]:
    """Advance track lifecycle on missed frame (Occlusion Memory + Negative Evidence)."""
    track.missed_frames += 1
    if cfg.enable_negative_evidence:
        miss_reason, decay = classify_missing_observation(track, active_tracks, frame_wh, cfg)
        track.negative_evidence = min(1.5, track.negative_evidence + decay)
    else:
        miss_reason = "missed_observation"
        track.negative_evidence = min(1.5, track.negative_evidence + 0.25)

    event_type = "missed"
    if track.identity_state == IdentityState.TENTATIVE:
        if track.missed_frames > cfg.tentative_max_missed:
            track.identity_state = IdentityState.TERMINATED
            event_type = "terminated_tentative"
    elif track.identity_state in (IdentityState.CONFIRMED, IdentityState.RECOVERED):
        track.identity_state = IdentityState.LOST
        track.total_occlusions += 1
        event_type = "lost_occlusion_buffer"
    elif track.identity_state == IdentityState.LOST and (
        track.missed_frames > cfg.occlusion_buffer
        or (miss_reason == "fov_exit_boundary" and track.missed_frames >= 3)
        or track.negative_evidence >= 1.60
    ):
        # Terminate if exceeded occlusion buffer, exited FOV, or negative evidence threshold
        track.identity_state = IdentityState.TERMINATED
        event_type = "terminated_lost"

    track.health_score = compute_track_health(track)
    track.last_event_reason = f"{miss_reason}(missed={track.missed_frames},neg={track.negative_evidence:.2f})"
    if track.identity_state != IdentityState.TERMINATED:
        track.history_frames.append(frame_idx)
        track.history_boxes.append(track.current_xyxy())
        track.history_provenance.append("predicted")
    return event_type, track.last_event_reason
