"""Scene-relative camera motion estimation (P1) and Smart Stationary Rejection (P0)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np

from microtrack.config import TrackerConfig
from microtrack.detector.base import Detection


class MotionState(StrEnum):
    UNKNOWN = "unknown"
    MOVING = "moving"
    TEMP_STOPPED = "temp_stopped"
    STATIONARY = "stationary"


@dataclass(slots=True)
class SceneMotionEstimate:
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    angle_rad: float = 0.0
    reliable: bool = False
    inliers: int = 0
    total_pts: int = 0
    reason: str = "uninitialized"
    affine_2x3: np.ndarray | None = None


class SceneMotionEstimator:
    """Estimates global camera shift from static background features using RANSAC."""

    def __init__(self, max_corners: int = 200, min_inliers: int = 15, min_inlier_ratio: float = 0.45) -> None:
        self.max_corners = max_corners
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def estimate(
        self,
        frame_bgr: np.ndarray,
        exclude_boxes: list[Detection] | None = None,
    ) -> SceneMotionEstimate:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._prev_gray = gray
            return SceneMotionEstimate(reliable=False, reason="first_frame")

        h, w = gray.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        if exclude_boxes:
            for det in exclude_boxes:
                x1 = max(0, int(det.x1) - 4)
                y1 = max(0, int(det.y1) - 4)
                x2 = min(w, int(det.x2) + 4)
                y2 = min(h, int(det.y2) + 4)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=15,
            mask=mask,
        )
        if pts_prev is None or len(pts_prev) < self.min_inliers:
            self._prev_gray = gray
            return SceneMotionEstimate(
                reliable=False,
                total_pts=0 if pts_prev is None else len(pts_prev),
                reason="low_texture",
            )

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts_prev, None)
        self._prev_gray = gray

        if pts_curr is None or status is None:
            return SceneMotionEstimate(reliable=False, total_pts=len(pts_prev), reason="lk_failed")

        valid = status.reshape(-1) == 1
        p0 = pts_prev[valid].reshape(-1, 2)
        p1 = pts_curr[valid].reshape(-1, 2)
        if len(p0) < self.min_inliers:
            return SceneMotionEstimate(reliable=False, total_pts=len(p0), reason="insufficient_tracked_pts")

        M, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=500,
        )
        if M is None or inliers is None:
            return SceneMotionEstimate(reliable=False, total_pts=len(p0), reason="ransac_failed")

        inlier_count = int(inliers.sum())
        ratio = inlier_count / max(1, len(p0))
        dx = float(M[0, 2])
        dy = float(M[1, 2])
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        angle = float(np.arctan2(M[1, 0], M[0, 0]))

        # Sanity bounds: reject wild camera jumps or low inlier ratio
        reliable = (
            inlier_count >= self.min_inliers
            and ratio >= self.min_inlier_ratio
            and abs(dx) < 80.0
            and abs(dy) < 80.0
            and 0.90 <= scale <= 1.10
        )
        reason = "ok" if reliable else f"unreliable_fit(inliers={inlier_count},ratio={ratio:.2f})"
        return SceneMotionEstimate(
            dx=dx,
            dy=dy,
            scale=scale,
            angle_rad=angle,
            reliable=reliable,
            inliers=inlier_count,
            total_pts=len(p0),
            reason=reason,
            affine_2x3=M if reliable else None,
        )


@dataclass
class MotionTracker:
    """Per-track Smart Stationary Rejection state machine with hysteresis."""

    cfg: TrackerConfig
    state: MotionState = MotionState.UNKNOWN
    positions: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=32))
    areas: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    smoothed_speed: float = 0.0
    stopped_frames: int = 0
    moving_frames: int = 0
    total_observed: int = 0
    last_reason: str = "init"

    def update(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        scene_shift: SceneMotionEstimate | None = None,
    ) -> MotionState:
        """Update motion state using scene-compensated displacement and hysteresis."""
        # If camera shifted reliably, compensate previous positions into current frame
        if scene_shift is not None and scene_shift.reliable and len(self.positions) > 0:
            compensated: deque[tuple[float, float]] = deque(maxlen=self.positions.maxlen)
            M = scene_shift.affine_2x3
            for px, py in self.positions:
                if M is not None:
                    nx = float(M[0, 0] * px + M[0, 1] * py + M[0, 2])
                    ny = float(M[1, 0] * px + M[1, 1] * py + M[1, 2])
                    compensated.append((nx, ny))
                else:
                    compensated.append((px + scene_shift.dx, py + scene_shift.dy))
            self.positions = compensated

        self.positions.append((cx, cy))
        self.areas.append(max(16.0, w * h))
        self.total_observed += 1

        if len(self.positions) < 2:
            self.last_reason = "insufficient_history"
            return self.state

        # Instantaneous step speed (px / frame)
        px0, py0 = self.positions[-2]
        inst_speed = float(np.hypot(cx - px0, cy - py0))
        alpha = 0.35
        self.smoothed_speed = alpha * inst_speed + (1.0 - alpha) * self.smoothed_speed

        # Net displacement over motion window
        win = min(len(self.positions), self.cfg.motion_window)
        wx0, wy0 = self.positions[-win]
        net_disp = float(np.hypot(cx - wx0, cy - wy0))
        mean_area = float(np.mean(list(self.areas)[-win:]))
        norm_disp = net_disp / (float(np.sqrt(mean_area)) + 1e-6)

        # Sustained displacement required to transition from UNKNOWN -> MOVING
        # (prevents 1-2 frames of detector jitter from locking a parked bike as MOVING)
        is_sustained_moving = (
            net_disp >= self.cfg.min_disp_px and norm_disp >= self.cfg.min_norm_disp
        )
        is_resuming_moving = is_sustained_moving or (
            self.smoothed_speed >= self.cfg.resume_vel_high and net_disp >= self.cfg.min_disp_px * 0.75 and win >= 3
        )

        if self.state == MotionState.UNKNOWN:
            if is_sustained_moving:
                self.state = MotionState.MOVING
                self.moving_frames += 1
                self.stopped_frames = 0
                self.last_reason = f"confirmed_moving(disp={net_disp:.1f}px,norm={norm_disp:.2f})"
            elif (
                len(self.positions) >= min(6, self.cfg.motion_window)
                and net_disp < self.cfg.min_disp_px * 0.6
                and self.smoothed_speed < self.cfg.stop_vel_low
            ) or len(self.positions) >= self.cfg.motion_window:
                self.state = MotionState.STATIONARY
                self.stopped_frames += 1
                self.last_reason = f"initial_stationary(disp={net_disp:.1f}px,norm={norm_disp:.2f})"
            else:
                self.last_reason = f"observing(win={len(self.positions)})"

        elif self.state == MotionState.MOVING:
            if self.smoothed_speed < self.cfg.stop_vel_low and net_disp < self.cfg.min_disp_px:
                self.stopped_frames += 1
                if self.stopped_frames >= 3:
                    self.state = MotionState.TEMP_STOPPED
                    self.last_reason = f"temp_stopped(vel={self.smoothed_speed:.2f})"
            else:
                self.stopped_frames = 0
                self.moving_frames += 1
                self.last_reason = f"moving(vel={self.smoothed_speed:.2f},norm={norm_disp:.2f})"

        elif self.state == MotionState.TEMP_STOPPED:
            if is_resuming_moving:
                self.state = MotionState.MOVING
                self.stopped_frames = 0
                self.moving_frames += 1
                self.last_reason = f"resumed_moving(disp={net_disp:.1f}px)"
            else:
                self.stopped_frames += 1
                if self.stopped_frames >= self.cfg.stationary_timeout:
                    self.state = MotionState.STATIONARY
                    self.last_reason = f"timed_out_to_stationary({self.stopped_frames}f)"
                else:
                    self.last_reason = f"holding_temp_stop({self.stopped_frames}f)"

        elif self.state == MotionState.STATIONARY:
            if is_sustained_moving and net_disp >= self.cfg.min_disp_px * 1.25:
                self.state = MotionState.MOVING
                self.stopped_frames = 0
                self.moving_frames += 1
                self.last_reason = f"stationary_resumed(disp={net_disp:.1f}px)"
            else:
                self.stopped_frames += 1
                self.last_reason = f"stationary(disp={net_disp:.1f}px)"

        return self.state
