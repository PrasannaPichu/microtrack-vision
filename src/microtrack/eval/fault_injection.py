"""Automated Fault Injection (P0): deterministic synthetic streams & video perturbations."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from microtrack.detector.base import Detection
from microtrack.eval.metrics import GroundTruthBox


@dataclass(slots=True)
class SyntheticScenario:
    name: str
    frames_detections: list[list[Detection]]
    ground_truth: list[GroundTruthBox]
    frame_wh: tuple[int, int] = (1280, 720)


def generate_synthetic_traffic_scenario(
    num_frames: int = 80,
    seed: int = 42,
) -> SyntheticScenario:
    """Deterministic synthetic detection stream with:
    - GT 1: Tiny moving motorcycle (24x28 px) crossing left->right, occluded on frames 30..34
    - GT 2: Tiny moving bicycle (22x26 px) crossing diagonally, intersecting GT 1 near frame 24
    - GT 3: Parked stationary motorcycle (28x32 px) with 1.5 px jitter (must be suppressed!)
    - GT 4: Vehicle that enters at frame 15 and exits right border at frame 60
    """
    rng = np.random.default_rng(seed)
    frames_dets: list[list[Detection]] = []
    gt_boxes: list[GroundTruthBox] = []

    for f in range(num_frames):
        dets: list[Detection] = []

        # GT 1: moving left->right, occluded frames 30..34
        cx1 = 120.0 + f * 9.0
        cy1 = 300.0 + np.sin(f * 0.05) * 4.0
        w1, h1 = 24.0, 28.0
        gt_boxes.append(
            GroundTruthBox(f, 1, 3, cx1 - w1 / 2, cy1 - h1 / 2, cx1 + w1 / 2, cy1 + h1 / 2, is_moving=True)
        )
        if not (30 <= f <= 34):
            jx, jy = rng.normal(0, 0.8, size=2)
            dets.append(
                Detection(
                    cx1 - w1 / 2 + jx,
                    cy1 - h1 / 2 + jy,
                    cx1 + w1 / 2 + jx,
                    cy1 + h1 / 2 + jy,
                    confidence=0.82,
                    class_id=3,
                    class_name="motorcycle",
                    source_pass="synthetic",
                )
            )

        # GT 2: moving top-left -> bottom-right, crossing GT 1 around frame 24
        cx2 = 160.0 + f * 7.5
        cy2 = 180.0 + f * 5.0
        w2, h2 = 22.0, 26.0
        gt_boxes.append(
            GroundTruthBox(f, 2, 1, cx2 - w2 / 2, cy2 - h2 / 2, cx2 + w2 / 2, cy2 + h2 / 2, is_moving=True)
        )
        jx2, jy2 = rng.normal(0, 0.8, size=2)
        dets.append(
            Detection(
                cx2 - w2 / 2 + jx2,
                cy2 - h2 / 2 + jy2,
                cx2 + w2 / 2 + jx2,
                cy2 + h2 / 2 + jy2,
                confidence=0.78,
                class_id=1,
                class_name="bicycle",
                source_pass="synthetic",
            )
        )

        # GT 3: Stationary parked motorcycle with realistic detector jitter (must NOT be public moving)
        cx3 = 900.0 + float(rng.normal(0, 1.0))
        cy3 = 520.0 + float(rng.normal(0, 1.0))
        w3, h3 = 28.0, 32.0
        gt_boxes.append(
            GroundTruthBox(f, 3, 3, cx3 - w3 / 2, cy3 - h3 / 2, cx3 + w3 / 2, cy3 + h3 / 2, is_moving=False)
        )
        dets.append(
            Detection(
                cx3 - w3 / 2,
                cy3 - h3 / 2,
                cx3 + w3 / 2,
                cy3 + h3 / 2,
                confidence=0.88,
                class_id=3,
                class_name="motorcycle",
                source_pass="synthetic",
            )
        )

        # GT 4: Entry at frame 15, exit at frame 60
        if 15 <= f <= 60:
            cx4 = 800.0 + (f - 15) * 10.5
            cy4 = 400.0
            w4, h4 = 26.0, 30.0
            if cx4 < 1275.0:
                gt_boxes.append(
                    GroundTruthBox(f, 4, 3, cx4 - w4 / 2, cy4 - h4 / 2, cx4 + w4 / 2, cy4 + h4 / 2, is_moving=True)
                )
                dets.append(
                    Detection(
                        cx4 - w4 / 2,
                        cy4 - h4 / 2,
                        cx4 + w4 / 2,
                        cy4 + h4 / 2,
                        confidence=0.75,
                        class_id=3,
                        class_name="motorcycle",
                        source_pass="synthetic",
                    )
                )

        frames_dets.append(dets)

    return SyntheticScenario(name="crossing_occlusion_stationary_exit", frames_detections=frames_dets, ground_truth=gt_boxes)


def inject_video_fault(frame_bgr: np.ndarray, fault: str, frame_idx: int) -> np.ndarray:
    """Apply deterministic visual fault injection to a video frame for robustness testing."""
    if fault == "blur":
        return np.asarray(cv2.GaussianBlur(frame_bgr, (9, 9), sigmaX=2.5))
    if fault == "low_light":
        return np.asarray(np.clip(frame_bgr.astype(np.float32) * 0.45, 0, 255), dtype=np.uint8)
    if fault == "shake":
        dx = int(round(6.0 * np.sin(frame_idx * 0.9)))
        dy = int(round(4.0 * np.cos(frame_idx * 1.1)))
        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        return np.asarray(
            cv2.warpAffine(frame_bgr, M, (frame_bgr.shape[1], frame_bgr.shape[0]), borderMode=cv2.BORDER_REFLECT)
        )
    return frame_bgr
