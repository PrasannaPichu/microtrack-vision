"""Independent NumPy 8-state Kalman Filter with Joseph-form covariance update.

State vector x = [cx, cy, w, h, vx, vy, vw, vh]^T
Measurement z = [cx, cy, w, h]^T
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanState:
    mean: np.ndarray  # (8,)
    cov: np.ndarray  # (8, 8)


class KalmanFilter8D:
    """Constant-velocity 8D bounding-box Kalman Filter in pure NumPy."""

    def __init__(
        self,
        process_noise_pos: float = 2.0,
        process_noise_vel: float = 4.0,
        process_noise_size: float = 1.0,
        meas_noise_pos: float = 3.0,
        meas_noise_size: float = 2.5,
        min_dim: float = 4.0,
    ) -> None:
        self.process_noise_pos = process_noise_pos
        self.process_noise_vel = process_noise_vel
        self.process_noise_size = process_noise_size
        self.meas_noise_pos = meas_noise_pos
        self.meas_noise_size = meas_noise_size
        self.min_dim = min_dim

        # Observation matrix H: maps 8D state -> 4D [cx, cy, w, h]
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self._H[3, 3] = 1.0
        self._I8 = np.eye(8, dtype=np.float64)

    def initiate(self, meas_cxcywh: np.ndarray) -> KalmanState:
        """Create initial state from [cx, cy, w, h] measurement."""
        z = np.asarray(meas_cxcywh, dtype=np.float64).reshape(4)
        z[2] = max(z[2], self.min_dim)
        z[3] = max(z[3], self.min_dim)

        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = z

        # Initial uncertainty: moderate on position/size, higher on unknown velocity (in px/s)
        inv_dt = 10.0
        std = np.array(
            [
                2.0 * self.meas_noise_pos,
                2.0 * self.meas_noise_pos,
                2.0 * self.meas_noise_size,
                2.0 * self.meas_noise_size,
                10.0 * self.process_noise_vel * inv_dt,
                10.0 * self.process_noise_vel * inv_dt,
                4.0 * self.process_noise_size * inv_dt,
                4.0 * self.process_noise_size * inv_dt,
            ],
            dtype=np.float64,
        )
        cov = np.diag(std**2)
        return KalmanState(mean=mean, cov=cov)

    def _transition_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        return F

    def _process_noise_cov(self, dt: float, w: float, h: float) -> np.ndarray:
        # Scale noise softly with object size; velocities are in px/s (divide per-frame noise by dt)
        scale = max(0.5, min(2.5, 0.5 * (w + h) / 30.0))
        dt_eff = max(dt, 1e-2)
        q_pos = (self.process_noise_pos * scale) ** 2
        q_size = (self.process_noise_size * scale) ** 2
        q_vel = (self.process_noise_vel * scale / dt_eff) ** 2
        q_vsize = (self.process_noise_size * 0.5 / dt_eff) ** 2
        return np.diag([q_pos, q_pos, q_size, q_size, q_vel, q_vel, q_vsize, q_vsize])

    def _measurement_noise_cov(self, w: float, h: float) -> np.ndarray:
        scale = max(0.5, min(2.5, 0.5 * (w + h) / 30.0))
        r_pos = (self.meas_noise_pos * scale) ** 2
        r_size = (self.meas_noise_size * scale) ** 2
        return np.diag([r_pos, r_pos, r_size, r_size])

    def predict(
        self,
        state: KalmanState,
        dt: float = 0.1,
        frame_wh: tuple[int, int] | None = None,
    ) -> KalmanState:
        """Predict next state over elapsed time dt."""
        F = self._transition_matrix(dt)
        Q = self._process_noise_cov(dt, float(state.mean[2]), float(state.mean[3]))

        mean = F @ state.mean
        mean[2] = max(mean[2], self.min_dim)
        mean[3] = max(mean[3], self.min_dim)
        if frame_wh is not None:
            fw, fh = frame_wh
            mean[0] = float(np.clip(mean[0], 0.0, float(fw)))
            mean[1] = float(np.clip(mean[1], 0.0, float(fh)))
            mean[2] = float(np.clip(mean[2], self.min_dim, float(fw)))
            mean[3] = float(np.clip(mean[3], self.min_dim, float(fh)))

        cov = F @ state.cov @ F.T + Q
        cov = 0.5 * (cov + cov.T)
        return KalmanState(mean=mean, cov=cov)

    def project(self, state: KalmanState) -> tuple[np.ndarray, np.ndarray]:
        """Project state to measurement space (mean_z, S)."""
        mean_z = self._H @ state.mean
        R = self._measurement_noise_cov(float(state.mean[2]), float(state.mean[3]))
        S = self._H @ state.cov @ self._H.T + R
        S = 0.5 * (S + S.T) + 1e-6 * np.eye(4, dtype=np.float64)
        return mean_z, S

    def update(
        self,
        state: KalmanState,
        meas_cxcywh: np.ndarray,
        frame_wh: tuple[int, int] | None = None,
    ) -> KalmanState:
        """Update state with measurement using numerically stable solve & Joseph form."""
        z = np.asarray(meas_cxcywh, dtype=np.float64).reshape(4)
        z[2] = max(z[2], self.min_dim)
        z[3] = max(z[3], self.min_dim)

        mean_z, S = self.project(state)
        R = self._measurement_noise_cov(float(state.mean[2]), float(state.mean[3]))

        # K = P H^T S^-1  =>  K^T = solve(S, H P)
        HP = self._H @ state.cov  # (4, 8)
        K = np.linalg.solve(S, HP).T  # (8, 4)

        innovation = z - mean_z
        mean = state.mean + K @ innovation
        mean[2] = max(mean[2], self.min_dim)
        mean[3] = max(mean[3], self.min_dim)
        if frame_wh is not None:
            fw, fh = frame_wh
            mean[0] = float(np.clip(mean[0], 0.0, float(fw)))
            mean[1] = float(np.clip(mean[1], 0.0, float(fh)))
            mean[2] = float(np.clip(mean[2], self.min_dim, float(fw)))
            mean[3] = float(np.clip(mean[3], self.min_dim, float(fh)))

        # Joseph stabilized covariance update: (I - KH) P (I - KH)^T + K R K^T
        I_KH = self._I8 - K @ self._H
        cov = I_KH @ state.cov @ I_KH.T + K @ R @ K.T
        cov = 0.5 * (cov + cov.T)
        return KalmanState(mean=mean, cov=cov)

    def mahalanobis_sq(self, state: KalmanState, meas_cxcywh: np.ndarray) -> float:
        """Compute squared Mahalanobis distance between predicted state and measurement."""
        z = np.asarray(meas_cxcywh, dtype=np.float64).reshape(4)
        mean_z, S = self.project(state)
        diff = z - mean_z
        # Solve S x = diff instead of inverting S
        sol = np.linalg.solve(S, diff)
        d2 = float(diff @ sol)
        return max(0.0, d2)
