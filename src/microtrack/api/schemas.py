"""Typed Pydantic v2 schemas for FastAPI /api/v1."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    device_available: str


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    sha256: str


class RunCreateRequest(BaseModel):
    video_id: str | None = None
    preset_id: str | None = None
    source_path: str | None = None
    model_name: Literal["yolo11n", "yolo26n", "yolo26s"] = "yolo26s"
    tiling_mode: Literal["baseline", "fixed_tile", "adaptive"] = "adaptive"
    input_size: int = Field(default=960, ge=320, le=1280)
    weak_conf_thresh: float = Field(default=0.10, ge=0.01, le=0.9)
    strong_conf_thresh: float = Field(default=0.50, ge=0.05, le=0.99)
    enable_scene_motion: bool = True
    enable_decision_buffer: bool = True
    enable_negative_evidence: bool = True
    enable_budget_controller: bool = True
    enable_rewind_recovery: bool = False
    show_debug_overlays: bool = False
    max_frames: int | None = Field(default=None, ge=1, le=5000)


class RunResponse(BaseModel):
    run_id: str
    status: str
    source_filename: str
    source_sha256: str
    config_sha256: str
    weights_sha256: str
    device: str
    hardware_info: dict[str, Any]
    total_frames: int
    processed_frames: int
    achieved_fps: float
    wall_time_sec: float
    error_message: str | None = None
    created_at: str
    completed_at: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
