"""Normalized detection schema and detector adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class Detection:
    """Normalized single-object detection in frame pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    source_pass: str = "full_frame"  # full_frame | tile | adaptive | rewind
    tile_id: str | None = None

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float64)

    def as_cxcywh(self) -> np.ndarray:
        return np.array([self.cx, self.cy, self.width, self.height], dtype=np.float64)

    def is_tiny(self, area_thresh: float = 1600.0) -> bool:
        return self.area < area_thresh


@dataclass(slots=True)
class InferenceRegion:
    """Metadata describing an image region passed to the detector."""

    region_id: str
    x1: int
    y1: int
    x2: int
    y2: int
    reason: str
    latency_ms: float = 0.0
    det_count: int = 0
    extra: dict[str, str] = field(default_factory=dict)


class DetectorAdapter(ABC):
    """Abstract base class for swappable object detectors (predict-only)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable detector identifier."""

    @property
    @abstractmethod
    def device_used(self) -> str:
        """Actual runtime device (mps, cuda, cpu)."""

    @property
    @abstractmethod
    def weights_sha256(self) -> str:
        """SHA-256 hash of loaded weights file."""

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float,
        imgsz: int,
        source_pass: str = "full_frame",
        tile_id: str | None = None,
    ) -> list[Detection]:
        """Run object detection on a BGR image and return normalized detections."""


class FrameSource(Protocol):
    """Protocol for sequential frame providers."""

    def __iter__(self): ...
