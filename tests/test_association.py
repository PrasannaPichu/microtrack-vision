import numpy as np

from microtrack.config import TrackerConfig
from microtrack.detector.base import Detection
from microtrack.tracker.association import associate_tracks_to_detections, bbox_iou_xyxy
from microtrack.tracker.kalman import KalmanFilter8D


def test_bbox_iou_zero_area_safe() -> None:
    a = np.array([10.0, 10.0, 10.0, 10.0])
    b = np.array([10.0, 10.0, 20.0, 20.0])
    assert bbox_iou_xyxy(a, b) == 0.0


def test_association_empty_and_gating() -> None:
    kf = KalmanFilter8D()
    cfg = TrackerConfig()
    res_empty = associate_tracks_to_detections([], [], [], kf, cfg)
    assert res_empty.matches == []
    assert res_empty.unmatched_tracks == []
    assert res_empty.unmatched_dets == []

    # Far-away detection must be rejected via gating + dummy unmatched node
    s1 = kf.initiate(np.array([100.0, 100.0, 24.0, 28.0]))
    det_far = Detection(900.0, 500.0, 924.0, 528.0, 0.9, 3, "motorcycle")
    res_far = associate_tracks_to_detections([s1], [3], [det_far], kf, cfg)
    assert len(res_far.matches) == 0
    assert res_far.unmatched_tracks == [0]
    assert res_far.unmatched_dets == [0]


def test_association_near_tie_detection() -> None:
    kf = KalmanFilter8D()
    cfg = TrackerConfig(tie_margin=0.25)
    s1 = kf.initiate(np.array([200.0, 200.0, 24.0, 28.0]))
    d1 = Detection(188.0, 186.0, 212.0, 214.0, 0.85, 3, "motorcycle")
    d2 = Detection(190.0, 187.0, 214.0, 215.0, 0.84, 3, "motorcycle")
    res = associate_tracks_to_detections([s1], [3], [d1, d2], kf, cfg)
    assert len(res.matches) == 1
    assert len(res.ambiguous_pairs) == 1
