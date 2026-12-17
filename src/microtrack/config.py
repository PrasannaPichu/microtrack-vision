"""Validated configuration schemas for MicroTrack Vision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class VideoConfig(BaseModel):
    target_width: int = Field(default=1280, ge=320, le=3840)
    target_height: int = Field(default=720, ge=240, le=2160)
    target_fps: float = Field(default=10.0, gt=0.0, le=60.0)
    min_duration_sec: float = Field(default=30.0, gt=0.0)
    max_duration_sec: float = Field(default=300.0, gt=0.0)
    max_upload_mb: int = Field(default=500, ge=1)


class DetectorConfig(BaseModel):
    model_name: Literal["yolo11n", "yolo26n", "yolo26s"] = "yolo26s"
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    input_size: int = Field(default=960, ge=320, le=1920)
    weak_conf_thresh: float = Field(default=0.10, ge=0.01, le=0.95)
    strong_conf_thresh: float = Field(default=0.50, ge=0.05, le=0.99)
    # COCO class IDs: 1=bicycle, 3=motorcycle (small two-wheelers)
    target_class_ids: list[int] = Field(default_factory=lambda: [1, 3])
    tiny_area_px: float = Field(default=1600.0, gt=0.0)  # ~40x40 px


class TilingConfig(BaseModel):
    mode: Literal["baseline", "fixed_tile", "adaptive"] = "adaptive"
    tile_size: int = Field(default=640, ge=256, le=1280)
    tile_overlap: float = Field(default=0.25, ge=0.0, le=0.5)
    max_extra_tiles: int = Field(default=4, ge=0, le=16)
    exploration_interval: int = Field(default=10, ge=1)
    nms_iou_thresh: float = Field(default=0.55, ge=0.1, le=0.95)


class TrackerConfig(BaseModel):
    dt: float = Field(default=0.1, gt=0.0)
    process_noise_pos: float = Field(default=2.0, gt=0.0)
    process_noise_vel: float = Field(default=4.0, gt=0.0)
    process_noise_size: float = Field(default=1.0, gt=0.0)
    meas_noise_pos: float = Field(default=3.0, gt=0.0)
    meas_noise_size: float = Field(default=2.5, gt=0.0)

    # Association weights & gating
    iou_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    maha_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    dir_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    scale_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    mahalanobis_gate: float = Field(default=16.0, gt=0.0)
    unmatched_cost: float = Field(default=0.85, gt=0.0, le=2.0)
    class_mismatch_penalty: float = Field(default=0.45, ge=0.0, le=2.0)

    # Lifecycle & Occlusion Memory (P0)
    confirm_obs: int = Field(default=4, ge=1, le=20)
    tentative_max_missed: int = Field(default=2, ge=1, le=10)
    occlusion_buffer: int = Field(default=15, ge=1, le=60)

    # Smart Stationary Rejection (P0)
    motion_window: int = Field(default=8, ge=2, le=30)
    min_disp_px: float = Field(default=8.0, ge=0.0)
    min_norm_disp: float = Field(default=0.35, ge=0.0)
    stop_vel_low: float = Field(default=1.5, ge=0.0)
    resume_vel_high: float = Field(default=3.0, ge=0.0)
    stationary_timeout: int = Field(default=25, ge=5, le=200)

    # P1/P2 Innovations
    enable_scene_motion: bool = True
    enable_decision_buffer: bool = True
    decision_lookahead: int = Field(default=2, ge=1, le=5)
    tie_margin: float = Field(default=0.08, ge=0.0, le=0.5)
    enable_negative_evidence: bool = True
    enable_budget_controller: bool = True
    budget_ms_per_frame: float = Field(default=100.0, gt=10.0)
    enable_rewind_recovery: bool = False  # P2 offline enhancement


class PipelineConfig(BaseModel):
    seed: int = 42
    video: VideoConfig = Field(default_factory=VideoConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    weights_dir: Path = Field(default=Path("weights"))
    data_dir: Path = Field(default=Path("data"))

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
