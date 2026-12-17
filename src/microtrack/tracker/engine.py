"""Core tracking engine orchestrating all P0/P1/P2 tracking components."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from microtrack.config import PipelineConfig
from microtrack.detector.base import Detection, DetectorAdapter
from microtrack.tracker.association import associate_tracks_to_detections
from microtrack.tracker.evidence import IdentityDecisionBuffer, TemporalEvidenceAccumulator
from microtrack.tracker.kalman import KalmanFilter8D
from microtrack.tracker.lifecycle import (
    IdentityState,
    TrackRecord,
    update_track_on_match,
    update_track_on_miss,
)
from microtrack.tracker.motion_state import (
    MotionState,
    MotionTracker,
    SceneMotionEstimate,
    SceneMotionEstimator,
)
from microtrack.tracker.rewind import SelectiveTimeRewind


@dataclass(slots=True)
class TrackEvent:
    frame_idx: int
    timestamp_sec: float
    track_id: int
    public_id: int | None
    event_type: str
    reason: str
    cost: float | None = None
    confidence: float | None = None
    provenance: str = "tracker"


@dataclass(slots=True)
class FrameTrackOutput:
    frame_idx: int
    timestamp_sec: float
    active_tracks: list[TrackRecord]
    public_tracks: list[TrackRecord]
    events: list[TrackEvent]
    scene_motion: SceneMotionEstimate
    tracker_latency_ms: float
    ambiguous_count: int


@dataclass
class BudgetController:
    """Computational Budget Controller (P1) — nominal 100 ms/frame for 10 FPS."""

    budget_ms: float = 100.0
    max_extra_tiles: int = 4

    def allowed_extra_tiles(self, base_latency_ms: float) -> int:
        remaining = self.budget_ms - base_latency_ms
        if remaining <= 10.0:
            return 0
        # Reserve ~15 ms per extra tile + ~10 ms for tracker/render
        affordable = int((remaining - 10.0) // 15.0)
        return max(0, min(self.max_extra_tiles, affordable))


class MicroTrackerEngine:
    """Custom multi-object tracker for small moving two-wheelers."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        tcfg = cfg.tracker
        self.kf = KalmanFilter8D(
            process_noise_pos=tcfg.process_noise_pos,
            process_noise_vel=tcfg.process_noise_vel,
            process_noise_size=tcfg.process_noise_size,
            meas_noise_pos=tcfg.meas_noise_pos,
            meas_noise_size=tcfg.meas_noise_size,
        )
        self.scene_estimator = SceneMotionEstimator()
        self.accumulator = TemporalEvidenceAccumulator(
            weak_thresh=cfg.detector.weak_conf_thresh,
            strong_thresh=cfg.detector.strong_conf_thresh,
        )
        self.decision_buffer = IdentityDecisionBuffer(lookahead_frames=tcfg.decision_lookahead)
        self.budget = BudgetController(
            budget_ms=tcfg.budget_ms_per_frame,
            max_extra_tiles=cfg.tiling.max_extra_tiles,
        )
        self.rewind = SelectiveTimeRewind() if tcfg.enable_rewind_recovery else None

        self.tracks: list[TrackRecord] = []
        self.archived_tracks: list[TrackRecord] = []
        self.all_events: list[TrackEvent] = []
        self._next_internal_id = 1
        self._next_public_id = 1

    def _alloc_internal_id(self) -> int:
        tid = self._next_internal_id
        self._next_internal_id += 1
        return tid

    def _alloc_public_id(self) -> int:
        pid = self._next_public_id
        self._next_public_id += 1
        return pid

    def step(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray | None,
        detections: list[Detection],
        frame_wh: tuple[int, int],
        dt: float | None = None,
        detector: DetectorAdapter | None = None,
    ) -> FrameTrackOutput:
        """Process a single ordered frame and return tracks & provenance events."""
        t0 = time.perf_counter()
        tcfg = self.cfg.tracker
        dt_eff = dt if dt is not None else tcfg.dt
        ts_sec = frame_idx * dt_eff
        frame_events: list[TrackEvent] = []

        if self.rewind is not None and frame_bgr is not None:
            self.rewind.push_frame(frame_idx, frame_bgr)

        # 1. Scene-relative camera motion estimation (P1)
        if tcfg.enable_scene_motion and frame_bgr is not None:
            scene_motion = self.scene_estimator.estimate(frame_bgr, exclude_boxes=detections)
        else:
            scene_motion = SceneMotionEstimate(reliable=False, reason="disabled_or_no_frame")

        # 2. Temporal Evidence Accumulator for weak detections (P1)
        accepted_dets, _weak_remaining = self.accumulator.filter_and_accumulate(detections, frame_idx)

        # 3. Predict all non-terminated tracks
        prev_positions: list[np.ndarray] = []
        for trk in self.tracks:
            prev_positions.append(np.array([trk.kalman.mean[0], trk.kalman.mean[1]], dtype=np.float64))
            trk.kalman = self.kf.predict(trk.kalman, dt=dt_eff, frame_wh=frame_wh)

        # 4. Associate predicted tracks with accepted detections
        assoc = associate_tracks_to_detections(
            track_states=[t.kalman for t in self.tracks],
            track_class_ids=[t.class_id for t in self.tracks],
            detections=accepted_dets,
            kf=self.kf,
            cfg=tcfg,
            prev_positions=prev_positions,
        )

        # 5. Update matched tracks
        matched_track_indices = set()
        for ti, di, cand in assoc.matches:
            matched_track_indices.add(ti)
            trk = self.tracks[ti]
            det = accepted_dets[di]
            was_lost = trk.identity_state == IdentityState.LOST
            prev_obs_frame = trk.last_observed_frame
            prev_obs_box = trk.history_boxes[-1] if trk.history_boxes else trk.current_xyxy()

            trk.kalman = self.kf.update(trk.kalman, det.as_cxcywh(), frame_wh=frame_wh)
            trk.motion.update(det.cx, det.cy, det.width, det.height, scene_shift=scene_motion)

            ev_type, reason = update_track_on_match(
                trk, det, frame_idx, cand.total_cost, tcfg, self._alloc_public_id
            )
            frame_events.append(
                TrackEvent(
                    frame_idx=frame_idx,
                    timestamp_sec=ts_sec,
                    track_id=trk.track_id,
                    public_id=trk.public_id,
                    event_type=ev_type,
                    reason=reason,
                    cost=cand.total_cost,
                    confidence=det.confidence,
                    provenance=det.source_pass,
                )
            )

            # Selective Time-Rewind Recovery (P2) when recovering from occlusion
            if was_lost and self.rewind is not None and detector is not None and frame_idx - prev_obs_frame > 1:
                rec_obs = self.rewind.recover_gap(
                    track_id=trk.track_id,
                    class_id=trk.class_id,
                    start_frame=prev_obs_frame,
                    start_box=prev_obs_box,
                    end_frame=frame_idx,
                    end_box=(det.x1, det.y1, det.x2, det.y2),
                    detector=detector,
                )
                for r in rec_obs:
                    frame_events.append(
                        TrackEvent(
                            frame_idx=r.frame_idx,
                            timestamp_sec=r.frame_idx * dt_eff,
                            track_id=trk.track_id,
                            public_id=trk.public_id,
                            event_type="rewind_verified_recovery",
                            reason="pixel_verified_in_gap",
                            confidence=r.confidence,
                            provenance=r.provenance,
                        )
                    )

        # Register near-ties in Identity Decision Buffer (P1)
        if tcfg.enable_decision_buffer:
            for ti, di, margin in assoc.ambiguous_pairs:
                self.decision_buffer.register(
                    frame_idx=frame_idx,
                    track_id=self.tracks[ti].track_id,
                    det=accepted_dets[di],
                    margin=margin,
                )
            vel_map = {
                t.track_id: (float(t.kalman.mean[4]), float(t.kalman.mean[5]))
                for t in self.tracks
                if t.missed_frames == 0
            }
            for res in self.decision_buffer.resolve_with_tracks(frame_idx, vel_map):
                frame_events.append(
                    TrackEvent(
                        frame_idx=frame_idx,
                        timestamp_sec=ts_sec,
                        track_id=res.track_id,
                        public_id=None,
                        event_type="decision_buffer_resolved" if res.resolved else "decision_buffer_abstained",
                        reason=res.resolution_reason,
                        provenance="decision_buffer",
                    )
                )

        # 6. Handle unmatched tracks (Occlusion Memory + Negative Evidence)
        surviving_tracks: list[TrackRecord] = []
        for ti, trk in enumerate(self.tracks):
            if ti in matched_track_indices:
                surviving_tracks.append(trk)
                continue

            ev_type, reason = update_track_on_miss(trk, self.tracks, frame_idx, frame_wh, tcfg)
            frame_events.append(
                TrackEvent(
                    frame_idx=frame_idx,
                    timestamp_sec=ts_sec,
                    track_id=trk.track_id,
                    public_id=trk.public_id,
                    event_type=ev_type,
                    reason=reason,
                    provenance="negative_evidence",
                )
            )
            if trk.identity_state == IdentityState.TERMINATED:
                self.archived_tracks.append(trk)
            else:
                surviving_tracks.append(trk)

        # 7. Spawn new tentative tracks for unmatched detections
        for di in assoc.unmatched_dets:
            det = accepted_dets[di]
            kf_state = self.kf.initiate(det.as_cxcywh())
            motion_trk = MotionTracker(cfg=tcfg)
            motion_trk.update(det.cx, det.cy, det.width, det.height, scene_shift=scene_motion)
            new_trk = TrackRecord(
                track_id=self._alloc_internal_id(),
                class_id=det.class_id,
                class_name=det.class_name,
                kalman=kf_state,
                motion=motion_trk,
                created_frame=frame_idx,
                last_observed_frame=frame_idx,
                last_confidence=det.confidence,
                last_source_pass=det.source_pass,
                history_frames=[frame_idx],
                history_boxes=[(det.x1, det.y1, det.x2, det.y2)],
                history_provenance=["observed"],
            )
            surviving_tracks.append(new_trk)
            frame_events.append(
                TrackEvent(
                    frame_idx=frame_idx,
                    timestamp_sec=ts_sec,
                    track_id=new_trk.track_id,
                    public_id=None,
                    event_type="created_tentative",
                    reason=f"unmatched_det(conf={det.confidence:.2f})",
                    confidence=det.confidence,
                    provenance=det.source_pass,
                )
            )

        self.tracks = surviving_tracks
        self.all_events.extend(frame_events)

        public_tracks = [
            t
            for t in self.tracks
            if t.is_public and t.motion.state in (MotionState.MOVING, MotionState.TEMP_STOPPED)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameTrackOutput(
            frame_idx=frame_idx,
            timestamp_sec=ts_sec,
            active_tracks=list(self.tracks),
            public_tracks=public_tracks,
            events=frame_events,
            scene_motion=scene_motion,
            tracker_latency_ms=elapsed_ms,
            ambiguous_count=len(assoc.ambiguous_pairs),
        )

    def all_known_tracks(self) -> list[TrackRecord]:
        return self.archived_tracks + self.tracks
