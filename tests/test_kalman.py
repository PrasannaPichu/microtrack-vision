import numpy as np

from microtrack.tracker.kalman import KalmanFilter8D


def test_kalman_init_predict_update_and_psd() -> None:
    kf = KalmanFilter8D()
    state = kf.initiate(np.array([100.0, 200.0, 24.0, 30.0]))
    assert state.mean.shape == (8,)
    assert state.cov.shape == (8, 8)

    # Predict over dt=0.1s with frame bounds
    pred = kf.predict(state, dt=0.1, frame_wh=(1280, 720))
    assert pred.mean[2] >= 4.0 and pred.mean[3] >= 4.0
    assert np.allclose(pred.cov, pred.cov.T)
    assert np.all(np.linalg.eigvalsh(pred.cov) > 0)

    # Update with shifted measurement
    upd = kf.update(pred, np.array([108.0, 204.0, 25.0, 31.0]), frame_wh=(1280, 720))
    assert upd.mean[0] > 100.0
    assert upd.mean[4] > 0.0  # positive vx learned
    assert np.allclose(upd.cov, upd.cov.T)
    assert np.all(np.linalg.eigvalsh(upd.cov) > 0)


def test_kalman_positive_dim_and_clipping() -> None:
    kf = KalmanFilter8D(min_dim=4.0)
    state = kf.initiate(np.array([1279.0, 719.0, 1.0, 2.0]))
    assert state.mean[2] == 4.0 and state.mean[3] == 4.0
    pred = kf.predict(state, dt=0.2, frame_wh=(1280, 720))
    assert 0.0 <= pred.mean[0] <= 1280.0
    assert 0.0 <= pred.mean[1] <= 720.0
    assert pred.mean[2] >= 4.0 and pred.mean[3] >= 4.0


def test_kalman_mahalanobis_increases_with_distance() -> None:
    kf = KalmanFilter8D()
    state = kf.initiate(np.array([300.0, 300.0, 20.0, 25.0]))
    d_near = kf.mahalanobis_sq(state, np.array([302.0, 301.0, 20.0, 25.0]))
    d_far = kf.mahalanobis_sq(state, np.array([500.0, 500.0, 20.0, 25.0]))
    assert d_near < d_far
