"""Custom weighted association cost, gating, and linear assignment with dummy nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from microtrack.config import TrackerConfig
from microtrack.detector.base import Detection
from microtrack.tracker.kalman import KalmanFilter8D, KalmanState


@dataclass(slots=True)
class AssociationCandidate:
    track_idx: int
    det_idx: int
    total_cost: float
    iou_cost: float
    maha_cost: float
    dir_cost: float
    scale_cost: float
    class_penalty: float


@dataclass(slots=True)
class AssociationResult:
    matches: list[tuple[int, int, AssociationCandidate]]
    unmatched_tracks: list[int]
    unmatched_dets: list[int]
    ambiguous_pairs: list[tuple[int, int, float]]  # (track_idx, det_idx, margin)
    cost_matrix: np.ndarray


def bbox_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes safely (zero-area guard)."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def cxcywh_to_xyxy(cxcywh: np.ndarray) -> np.ndarray:
    cx, cy, w, h = float(cxcywh[0]), float(cxcywh[1]), max(1.0, float(cxcywh[2])), max(1.0, float(cxcywh[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def associate_tracks_to_detections(
    track_states: list[KalmanState],
    track_class_ids: list[int],
    detections: list[Detection],
    kf: KalmanFilter8D,
    cfg: TrackerConfig,
    prev_positions: list[np.ndarray] | None = None,
) -> AssociationResult:
    """Associate predicted track states to detections using Hungarian + dummy unmatched nodes.

    Dummy unmatched columns/rows ensure infeasible or overly expensive matches are
    explicitly rejected rather than forced.
    """
    n_tracks = len(track_states)
    n_dets = len(detections)

    if n_tracks == 0 or n_dets == 0:
        return AssociationResult(
            matches=[],
            unmatched_tracks=list(range(n_tracks)),
            unmatched_dets=list(range(n_dets)),
            ambiguous_pairs=[],
            cost_matrix=np.empty((n_tracks, n_dets), dtype=np.float64),
        )

    INF_COST = 1e6
    raw_costs = np.full((n_tracks, n_dets), INF_COST, dtype=np.float64)
    details: dict[tuple[int, int], AssociationCandidate] = {}

    for ti, t_state in enumerate(track_states):
        t_box = cxcywh_to_xyxy(t_state.mean[:4])
        t_w = max(1.0, float(t_state.mean[2]))
        t_h = max(1.0, float(t_state.mean[3]))
        t_vel = np.array([float(t_state.mean[4]), float(t_state.mean[5])], dtype=np.float64)
        vel_norm = float(np.linalg.norm(t_vel))
        t_cls = track_class_ids[ti]

        for di, det in enumerate(detections):
            det_cxcywh = det.as_cxcywh()
            maha_sq = kf.mahalanobis_sq(t_state, det_cxcywh)
            if maha_sq > cfg.mahalanobis_gate:
                continue

            iou = bbox_iou_xyxy(t_box, det.as_xyxy())
            iou_cost = 1.0 - iou
            maha_cost = min(1.0, maha_sq / cfg.mahalanobis_gate)

            # Scale consistency: symmetric log-ratio of width/height + hard scale-jump gate
            dw = abs(np.log(max(det.width, 1.0) / t_w))
            dh = abs(np.log(max(det.height, 1.0) / t_h))
            if dw > 0.85 or dh > 0.85:
                continue
            scale_cost = min(1.0, 0.5 * (dw + dh) / 1.0)

            # Direction consistency if track has meaningful velocity
            dir_cost = 0.0
            if vel_norm > 2.0 and prev_positions is not None:
                disp = np.array([det.cx - prev_positions[ti][0], det.cy - prev_positions[ti][1]], dtype=np.float64)
                disp_norm = float(np.linalg.norm(disp))
                if disp_norm > 1.0:
                    cos_sim = float(np.dot(t_vel, disp) / (vel_norm * disp_norm))
                    dir_cost = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))

            class_pen = 0.0 if t_cls == det.class_id else cfg.class_mismatch_penalty

            total = (
                cfg.iou_weight * iou_cost
                + cfg.maha_weight * maha_cost
                + cfg.dir_weight * dir_cost
                + cfg.scale_weight * scale_cost
                + class_pen
            )
            # Deterministic tiny tie-break on (ti, di) to avoid arbitrary solver variance
            total_tie = total + 1e-9 * (ti * 1000 + di)

            if total <= cfg.unmatched_cost:
                raw_costs[ti, di] = total_tie
                details[(ti, di)] = AssociationCandidate(
                    track_idx=ti,
                    det_idx=di,
                    total_cost=float(total),
                    iou_cost=float(iou_cost),
                    maha_cost=float(maha_cost),
                    dir_cost=float(dir_cost),
                    scale_cost=float(scale_cost),
                    class_penalty=float(class_pen),
                )

    # Augmented (n_tracks + n_dets) x (n_dets + n_tracks) matrix with dummy unmatched nodes
    # Top-left: track->det costs
    # Top-right: track->unmatched (diagonal = unmatched_cost)
    # Bottom-left: det->unmatched (diagonal = unmatched_cost)
    # Bottom-right: dummy->dummy = 0
    N = n_tracks + n_dets
    aug = np.full((N, N), INF_COST, dtype=np.float64)
    aug[:n_tracks, :n_dets] = raw_costs

    for ti in range(n_tracks):
        aug[ti, n_dets + ti] = cfg.unmatched_cost
    for di in range(n_dets):
        aug[n_tracks + di, di] = cfg.unmatched_cost
    aug[n_tracks:, n_dets:] = 0.0

    row_ind, col_ind = linear_sum_assignment(aug)

    matches: list[tuple[int, int, AssociationCandidate]] = []
    unmatched_tracks: list[int] = []
    unmatched_dets: list[int] = []

    for r, c in zip(row_ind, col_ind, strict=False):
        if r < n_tracks and c < n_dets:
            if (r, c) in details and aug[r, c] <= cfg.unmatched_cost:
                matches.append((r, c, details[(r, c)]))
            else:
                unmatched_tracks.append(r)
                unmatched_dets.append(c)
        elif r < n_tracks and c >= n_dets:
            unmatched_tracks.append(r)
        elif r >= n_tracks and c < n_dets:
            unmatched_dets.append(c)

    # Detect near-tied assignments for Identity Decision Buffer (P1)
    ambiguous_pairs: list[tuple[int, int, float]] = []
    for ti, di, cand in matches:
        row_valid = [raw_costs[ti, j] for j in range(n_dets) if j != di and raw_costs[ti, j] < INF_COST / 2]
        if row_valid:
            second_best = float(min(row_valid))
            margin = second_best - cand.total_cost
            if margin < cfg.tie_margin:
                ambiguous_pairs.append((ti, di, margin))

    unmatched_tracks.sort()
    unmatched_dets.sort()
    return AssociationResult(
        matches=matches,
        unmatched_tracks=unmatched_tracks,
        unmatched_dets=unmatched_dets,
        ambiguous_pairs=ambiguous_pairs,
        cost_matrix=raw_costs,
    )
