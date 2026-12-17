"""Fixed evaluation scoring protocol: Precision, Recall, IDF1, HOTA-style, IDSW, small-bin recall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from microtrack.tracker.association import bbox_iou_xyxy


@dataclass(slots=True)
class GroundTruthBox:
    frame_idx: int
    gt_id: int
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_moving: bool = True

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(slots=True)
class PredictedBox:
    frame_idx: int
    track_id: int
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


def evaluate_tracking(
    gt_boxes: list[GroundTruthBox],
    pred_boxes: list[PredictedBox],
    iou_thresh: float = 0.5,
    tiny_area_px: float = 1600.0,
) -> dict[str, Any]:
    """Evaluate predicted public moving tracks against ground-truth moving & stationary labels."""
    gt_by_frame: dict[int, list[GroundTruthBox]] = {}
    for g in gt_boxes:
        gt_by_frame.setdefault(g.frame_idx, []).append(g)

    pred_by_frame: dict[int, list[PredictedBox]] = {}
    for p in pred_boxes:
        pred_by_frame.setdefault(p.frame_idx, []).append(p)

    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    tp = 0
    fp = 0
    fn = 0
    stationary_fp = 0
    tiny_gt_total = 0
    tiny_gt_matched = 0
    id_switches = 0
    fragmentations = 0

    last_gt_to_pred: dict[int, int] = {}
    gt_was_tracked: dict[int, bool] = {}
    # For IDF1 & AssA: count (gt_id, pred_id) co-occurrences
    pair_counts: dict[tuple[int, int], int] = {}
    gt_id_totals: dict[int, int] = {}
    pred_id_totals: dict[int, int] = {}

    for fidx in all_frames:
        gts_all = gt_by_frame.get(fidx, [])
        gts_moving = [g for g in gts_all if g.is_moving]
        gts_stat = [g for g in gts_all if not g.is_moving]
        preds = pred_by_frame.get(fidx, [])

        for g in gts_moving:
            gt_id_totals[g.gt_id] = gt_id_totals.get(g.gt_id, 0) + 1
            if g.area < tiny_area_px:
                tiny_gt_total += 1
        for p in preds:
            pred_id_totals[p.track_id] = pred_id_totals.get(p.track_id, 0) + 1

        # Match predictions to moving GT boxes via Hungarian on IoU
        matched_gt = set()
        matched_pred = set()
        if gts_moving and preds:
            cost = np.ones((len(gts_moving), len(preds)), dtype=np.float64)
            for gi, g in enumerate(gts_moving):
                g_box = np.array([g.x1, g.y1, g.x2, g.y2], dtype=np.float64)
                for pi, p in enumerate(preds):
                    p_box = np.array([p.x1, p.y1, p.x2, p.y2], dtype=np.float64)
                    iou = bbox_iou_xyxy(g_box, p_box)
                    if iou >= iou_thresh:
                        cost[gi, pi] = 1.0 - iou
            r_ind, c_ind = linear_sum_assignment(cost)
            for gi, pi in zip(r_ind, c_ind, strict=False):
                if cost[gi, pi] <= (1.0 - iou_thresh):
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    g = gts_moving[gi]
                    p = preds[pi]
                    tp += 1
                    if g.area < tiny_area_px:
                        tiny_gt_matched += 1
                    pair_counts[(g.gt_id, p.track_id)] = pair_counts.get((g.gt_id, p.track_id), 0) + 1

                    if g.gt_id in last_gt_to_pred and last_gt_to_pred[g.gt_id] != p.track_id:
                        id_switches += 1
                    last_gt_to_pred[g.gt_id] = p.track_id
                    gt_was_tracked[g.gt_id] = True

        for gi, g in enumerate(gts_moving):
            if gi not in matched_gt:
                fn += 1
                if gt_was_tracked.get(g.gt_id, False):
                    fragmentations += 1
                    gt_was_tracked[g.gt_id] = False

        # Check unmatched predictions against stationary GT boxes
        for pi, p in enumerate(preds):
            if pi not in matched_pred:
                fp += 1
                p_box = np.array([p.x1, p.y1, p.x2, p.y2], dtype=np.float64)
                for gs in gts_stat:
                    gs_box = np.array([gs.x1, gs.y1, gs.x2, gs.y2], dtype=np.float64)
                    if bbox_iou_xyxy(p_box, gs_box) >= iou_thresh:
                        stationary_fp += 1
                        break

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    tiny_recall = tiny_gt_matched / max(1, tiny_gt_total) if tiny_gt_total > 0 else None

    # IDF1 via global ID assignment on pair_counts
    gt_ids = sorted(gt_id_totals.keys())
    pred_ids = sorted(pred_id_totals.keys())
    idtp = 0
    if gt_ids and pred_ids:
        id_cost = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                id_cost[i, j] = -pair_counts.get((gid, pid), 0)
        ri, ci = linear_sum_assignment(id_cost)
        for i, j in zip(ri, ci, strict=False):
            idtp += pair_counts.get((gt_ids[i], pred_ids[j]), 0)

    total_gt_obs = sum(gt_id_totals.values())
    total_pred_obs = sum(pred_id_totals.values())
    idf1 = (2.0 * idtp) / max(1, total_gt_obs + total_pred_obs)

    # HOTA-style score at iou_thresh: sqrt(DetA * AssA)
    det_a = tp / max(1, tp + fp + fn)
    ass_a = idtp / max(1, tp) if tp > 0 else 0.0
    hota_at_thresh = float(np.sqrt(det_a * ass_a))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "idf1": round(idf1, 4),
        "hota_50": round(hota_at_thresh, 4),
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "stationary_fp": stationary_fp,
        "tiny_gt_total": tiny_gt_total,
        "tiny_gt_matched": tiny_gt_matched,
        "tiny_recall": round(tiny_recall, 4) if tiny_recall is not None else None,
    }
