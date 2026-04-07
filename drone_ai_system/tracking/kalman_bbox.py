"""
Kalman Filter for bounding box smoothing.

State vector: [cx, cy, w, h, vcx, vcy, vw, vh]
  - cx, cy = bbox center
  - w, h   = bbox width/height
  - vcx, vcy, vw, vh = velocities

Measurement: [cx, cy, w, h]

This sits between DeepSORT output and the PID controller.
DeepSORT already has an internal Kalman filter for track association,
but this one smooths the final bbox coordinates seen by the PID —
eliminating the jitter that causes oscillation.
"""
import numpy as np
from typing import Tuple, Optional


class BBoxKalmanFilter:
    """
    Constant-velocity Kalman filter for a single bounding box.
    Call update() each frame with the latest detected bbox.
    Call predict() when no detection is available.
    """
    def __init__(self, process_noise: float = 1e-2,
                       measurement_noise: float = 1e-1,
                       initial_uncertainty: float = 1.0):

        self.n = 8   # state dim
        self.m = 4   # measurement dim

        # State transition matrix (constant velocity model)
        dt = 1.0
        self.F = np.eye(self.n)
        self.F[0, 4] = dt   # cx += vcx
        self.F[1, 5] = dt   # cy += vcy
        self.F[2, 6] = dt   # w  += vw
        self.F[3, 7] = dt   # h  += vh

        # Measurement matrix (observe cx, cy, w, h only)
        self.H = np.zeros((self.m, self.n))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Process noise covariance
        self.Q = np.eye(self.n) * process_noise
        self.Q[4:, 4:] *= 10.0   # higher noise on velocities

        # Measurement noise covariance
        self.R = np.eye(self.m) * measurement_noise

        # State and covariance (initialised on first update)
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self._initial_uncertainty = initial_uncertainty
        self.initialized = False

    def _bbox_to_state(self, bbox: Tuple[int,int,int,int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = float(x2 - x1)
        h  = float(y2 - y1)
        return np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float64)

    def _state_to_bbox(self) -> Tuple[int,int,int,int]:
        cx, cy, w, h = self.x[0], self.x[1], self.x[2], self.x[3]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return x1, y1, x2, y2

    def update(self, bbox: Tuple[int,int,int,int]) -> Tuple[int,int,int,int]:
        """Feed a new detection bbox. Returns smoothed bbox."""
        z = np.array([(bbox[0]+bbox[2])/2.0,
                      (bbox[1]+bbox[3])/2.0,
                      float(bbox[2]-bbox[0]),
                      float(bbox[3]-bbox[1])], dtype=np.float64)

        if not self.initialized:
            self.x = self._bbox_to_state(bbox)
            self.P = np.eye(self.n) * self._initial_uncertainty
            self.initialized = True
            return bbox

        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Update
        y = z - self.H @ x_pred                          # innovation
        S = self.H @ P_pred @ self.H.T + self.R          # innovation covariance
        K = P_pred @ self.H.T @ np.linalg.inv(S)         # Kalman gain

        self.x = x_pred + K @ y
        self.P = (np.eye(self.n) - K @ self.H) @ P_pred

        return self._state_to_bbox()

    def predict(self) -> Optional[Tuple[int,int,int,int]]:
        """Predict next position without a measurement (target temporarily lost)."""
        if not self.initialized:
            return None
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._state_to_bbox()

    def reset(self):
        self.x           = None
        self.P           = None
        self.initialized = False
