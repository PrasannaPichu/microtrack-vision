"""Full-frame, fixed overlapping tile, and Intelligent Adaptive Vision (P1) inference."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from microtrack.config import DetectorConfig, TilingConfig
from microtrack.detector.base import Detection, DetectorAdapter, InferenceRegion
from microtrack.tracker.association import bbox_iou_xyxy


@dataclass(slots=True)
class TiledInferenceResult:
    detections: list[Detection]
    regions: list[InferenceRegion]
    base_latency_ms: float
    total_latency_ms: float


def generate_tile_grid(
    frame_w: int,
    frame_h: int,
    tile_size: int,
    overlap: float,
) -> list[tuple[str, int, int, int, int]]:
    """Generate overlapping (tile_id, x1, y1, x2, y2) covering the full frame."""
    stride = max(64, int(tile_size * (1.0 - overlap)))
    xs = list(range(0, max(1, frame_w - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < frame_w:
        xs.append(max(0, frame_w - tile_size))

    ys = list(range(0, max(1, frame_h - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < frame_h:
        ys.append(max(0, frame_h - tile_size))

    tiles: list[tuple[str, int, int, int, int]] = []
    idx = 0
    for y1 in ys:
        for x1 in xs:
            x2 = min(frame_w, x1 + tile_size)
            y2 = min(frame_h, y1 + tile_size)
            tiles.append((f"tile_{idx}", x1, y1, x2, y2))
            idx += 1
    return tiles


def class_aware_nms(detections: list[Detection], iou_thresh: float = 0.55) -> list[Detection]:
    """Merge duplicate detections across full-frame and overlapping tiles."""
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []

    for cand in ordered:
        cand_box = cand.as_xyxy()
        suppressed = False
        for k in kept:
            if k.class_id != cand.class_id:
                continue
            if bbox_iou_xyxy(cand_box, k.as_xyxy()) >= iou_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


class AdaptiveVisionRunner:
    """Runs baseline, fixed-tile, or Intelligent Adaptive Vision (P1) detection."""

    def __init__(self, det_cfg: DetectorConfig, tile_cfg: TilingConfig) -> None:
        self.det_cfg = det_cfg
        self.tile_cfg = tile_cfg
        self._prev_gray: np.ndarray | None = None
        self._explore_cursor = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._explore_cursor = 0

    def _select_adaptive_tiles(
        self,
        frame_bgr: np.ndarray,
        base_dets: list[Detection],
        frame_idx: int,
        max_tiles: int,
    ) -> list[tuple[str, int, int, int, int, str]]:
        """Score grid tiles by tiny/uncertain detections, motion energy, and periodic exploration."""
        h, w = frame_bgr.shape[:2]
        grid = generate_tile_grid(w, h, self.tile_cfg.tile_size, self.tile_cfg.tile_overlap)
        if not grid or max_tiles <= 0:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        motion_map: np.ndarray | None = None
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._prev_gray)
            _, motion_map = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        self._prev_gray = gray

        scored: list[tuple[float, str, int, int, int, int, str]] = []
        for tid, x1, y1, x2, y2 in grid:
            score = 0.0
            reasons: list[str] = []

            # Count uncertain or tiny detections inside this tile
            for d in base_dets:
                if x1 <= d.cx <= x2 and y1 <= d.cy <= y2:
                    if d.is_tiny(self.det_cfg.tiny_area_px):
                        score += 2.0
                        reasons.append("tiny_target")
                    if d.confidence < self.det_cfg.strong_conf_thresh:
                        score += 1.5
                        reasons.append("uncertain_det")

            # Motion energy in tile
            if motion_map is not None:
                roi = motion_map[y1:y2, x1:x2]
                motion_ratio = float(np.count_nonzero(roi)) / max(1, roi.size)
                if motion_ratio > 0.004:
                    score += min(3.0, motion_ratio * 100.0)
                    reasons.append("motion_rich")

            reason_str = "+".join(sorted(set(reasons))) if reasons else "idle"
            scored.append((score, tid, x1, y1, x2, y2, reason_str))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected: list[tuple[str, int, int, int, int, str]] = []
        used_ids: set[str] = set()

        for sc, tid, x1, y1, x2, y2, rsn in scored:
            if len(selected) >= max_tiles:
                break
            if sc > 0.0:
                selected.append((tid, x1, y1, x2, y2, rsn))
                used_ids.add(tid)

        # Periodic broad exploration so undiscovered targets are not permanently missed
        if frame_idx % self.tile_cfg.exploration_interval == 0 and len(selected) < max_tiles:
            tid, x1, y1, x2, y2 = grid[self._explore_cursor % len(grid)]
            self._explore_cursor += 1
            if tid not in used_ids:
                selected.append((tid, x1, y1, x2, y2, "periodic_exploration"))

        return selected

    def run_frame(
        self,
        adapter: DetectorAdapter,
        frame_bgr: np.ndarray,
        frame_idx: int,
        allowed_extra_tiles: int | None = None,
    ) -> TiledInferenceResult:
        h, w = frame_bgr.shape[:2]
        regions: list[InferenceRegion] = []

        # 1. Full-frame base pass
        t0 = time.perf_counter()
        base_dets = adapter.detect(
            frame_bgr,
            conf_thresh=self.det_cfg.weak_conf_thresh,
            imgsz=self.det_cfg.input_size,
            source_pass="full_frame",
        )
        base_ms = (time.perf_counter() - t0) * 1000.0
        regions.append(
            InferenceRegion(
                region_id="full_frame",
                x1=0,
                y1=0,
                x2=w,
                y2=h,
                reason="base_full_frame",
                latency_ms=base_ms,
                det_count=len(base_dets),
            )
        )

        if self.tile_cfg.mode == "baseline":
            return TiledInferenceResult(
                detections=class_aware_nms(base_dets, self.tile_cfg.nms_iou_thresh),
                regions=regions,
                base_latency_ms=base_ms,
                total_latency_ms=base_ms,
            )

        # 2. Extra tile passes (fixed_tile or adaptive)
        if self.tile_cfg.mode == "fixed_tile":
            grid = generate_tile_grid(w, h, self.tile_cfg.tile_size, self.tile_cfg.tile_overlap)
            tiles_to_run = [(tid, x1, y1, x2, y2, "fixed_grid") for tid, x1, y1, x2, y2 in grid]
            pass_name = "tile"
        else:
            budget_cap = (
                self.tile_cfg.max_extra_tiles
                if allowed_extra_tiles is None
                else min(self.tile_cfg.max_extra_tiles, allowed_extra_tiles)
            )
            tiles_to_run = self._select_adaptive_tiles(frame_bgr, base_dets, frame_idx, budget_cap)
            pass_name = "adaptive"

        all_dets = list(base_dets)
        total_ms = base_ms

        for tid, x1, y1, x2, y2, rsn in tiles_to_run:
            crop = frame_bgr[y1:y2, x1:x2]
            t_tile = time.perf_counter()
            tile_dets = adapter.detect(
                crop,
                conf_thresh=self.det_cfg.weak_conf_thresh,
                imgsz=self.tile_cfg.tile_size,
                source_pass=pass_name,
                tile_id=tid,
            )
            tile_ms = (time.perf_counter() - t_tile) * 1000.0
            total_ms += tile_ms

            # Restore coordinates to full-frame space
            restored: list[Detection] = []
            for d in tile_dets:
                restored.append(
                    Detection(
                        x1=float(np.clip(d.x1 + x1, 0.0, float(w))),
                        y1=float(np.clip(d.y1 + y1, 0.0, float(h))),
                        x2=float(np.clip(d.x2 + x1, 0.0, float(w))),
                        y2=float(np.clip(d.y2 + y1, 0.0, float(h))),
                        confidence=d.confidence,
                        class_id=d.class_id,
                        class_name=d.class_name,
                        source_pass=pass_name,
                        tile_id=tid,
                    )
                )
            all_dets.extend(restored)
            regions.append(
                InferenceRegion(
                    region_id=tid,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    reason=rsn,
                    latency_ms=tile_ms,
                    det_count=len(restored),
                )
            )

        merged = class_aware_nms(all_dets, self.tile_cfg.nms_iou_thresh)
        return TiledInferenceResult(
            detections=merged,
            regions=regions,
            base_latency_ms=base_ms,
            total_latency_ms=total_ms,
        )
