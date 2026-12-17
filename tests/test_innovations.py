import numpy as np

from microtrack.config import DetectorConfig, TilingConfig
from microtrack.detector.base import Detection, DetectorAdapter
from microtrack.detector.tiling import AdaptiveVisionRunner, class_aware_nms, generate_tile_grid
from microtrack.eval.fault_injection import inject_video_fault


class DummyDetector(DetectorAdapter):
    @property
    def name(self) -> str:
        return "dummy"

    @property
    def device_used(self) -> str:
        return "cpu"

    @property
    def weights_sha256(self) -> str:
        return "dummy"

    def detect(self, image_bgr, conf_thresh, imgsz, source_pass="full_frame", tile_id=None):
        if source_pass == "full_frame":
            return [Detection(100, 100, 120, 120, 0.30, 3, "motorcycle", source_pass=source_pass)]
        return [Detection(20, 20, 40, 40, 0.75, 3, "motorcycle", source_pass=source_pass, tile_id=tile_id)]


def test_tiling_grid_and_nms_merge() -> None:
    grid = generate_tile_grid(1280, 720, tile_size=640, overlap=0.25)
    assert len(grid) >= 4
    d1 = Detection(100, 100, 130, 130, 0.85, 3, "motorcycle")
    d2 = Detection(102, 101, 131, 131, 0.60, 3, "motorcycle")
    merged = class_aware_nms([d1, d2], iou_thresh=0.55)
    assert len(merged) == 1
    assert merged[0].confidence == 0.85


def test_adaptive_vision_and_fault_injection() -> None:
    runner = AdaptiveVisionRunner(DetectorConfig(), TilingConfig(mode="adaptive", max_extra_tiles=2))
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = runner.run_frame(DummyDetector(), img, frame_idx=0, allowed_extra_tiles=2)
    assert len(res.regions) >= 2
    assert any(r.region_id != "full_frame" for r in res.regions)

    for fault in ("blur", "low_light", "shake"):
        perturbed = inject_video_fault(img, fault, 3)
        assert perturbed.shape == img.shape
