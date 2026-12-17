"""Ultralytics YOLO predict-only adapter with MPS/CUDA/CPU device selection and SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from microtrack.detector.base import Detection, DetectorAdapter

COCO_NAMES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class YoloDetectorAdapter(DetectorAdapter):
    """Swappable Ultralytics YOLO detector (predict mode only, never built-in track)."""

    def __init__(
        self,
        model_name: str = "yolo26n",
        weights_dir: Path = Path("weights"),
        device: str = "auto",
        target_class_ids: list[int] | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = resolve_device(device)
        self._target_class_ids = set(target_class_ids or [1, 3])
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_path = weights_dir / f"{model_name}.pt"
        if not weights_path.exists():
            # Ultralytics will download into current working dir if given bare name;
            # pass full path inside weights_dir to keep workspace clean.
            self._model = YOLO(str(weights_path))
        else:
            self._model = YOLO(str(weights_path))
        self._weights_path = weights_path
        self._weights_sha256 = sha256_file(weights_path) if weights_path.exists() else "unhashed"

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def device_used(self) -> str:
        return self._device

    @property
    def weights_sha256(self) -> str:
        return self._weights_sha256

    def warmup(self, imgsz: int = 640) -> None:
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self._model.predict(dummy, imgsz=imgsz, conf=0.25, device=self._device, verbose=False)
        if self._device == "mps":
            torch.mps.synchronize()
        elif self._device == "cuda":
            torch.cuda.synchronize()

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float,
        imgsz: int,
        source_pass: str = "full_frame",
        tile_id: str | None = None,
    ) -> list[Detection]:
        results = list(
            self._model.predict(
                image_bgr,
                imgsz=imgsz,
                conf=conf_thresh,
                classes=sorted(self._target_class_ids),
                device=self._device,
                verbose=False,
            )
        )
        if self._device == "mps":
            torch.mps.synchronize()
        elif self._device == "cuda":
            torch.cuda.synchronize()

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = np.asarray(boxes.xyxy.cpu() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy)
        confs = np.asarray(boxes.conf.cpu() if hasattr(boxes.conf, "cpu") else boxes.conf)
        clss = np.asarray(boxes.cls.cpu() if hasattr(boxes.cls, "cpu") else boxes.cls).astype(int)

        for box, conf, cid in zip(xyxy, confs, clss, strict=False):
            if cid not in self._target_class_ids:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(conf),
                    class_id=int(cid),
                    class_name=COCO_NAMES.get(int(cid), f"cls_{cid}"),
                    source_pass=source_pass,
                    tile_id=tile_id,
                )
            )
        return detections
