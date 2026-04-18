"""
Follow Engine — anti-oscillation tuned.

Oscillation sources addressed:
  1. Bbox jitter       — EMA smoothing on raw bbox before PID sees it
  2. Dead zone         — expanded + per-axis, no command near center
  3. Velocity ramping  — max slew rate limits how fast output can change
  4. Output smoothing  — final EMA on velocity output before sending
  5. Loss hysteresis   — brief grace period before declaring target lost
  6. LiDAR forward     — uses validated LiDAR distance when sensor is on-target
"""
import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict
from tracking.pid_controller import DroneTargetFollower

# ── Dead zones (fraction of frame) ───────────────────────────────────────────
DEADZONE_YAW  = 0.10
DEADZONE_VERT = 0.10
DEADZONE_DIST = 0.03

# ── Bbox EMA smoothing ────────────────────────────────────────────────────────
BBOX_ALPHA = 0.4

# ── Velocity slew rate (max change per second) ────────────────────────────────
MAX_SLEW_YAW  = 1.2
MAX_SLEW_FWD  = 0.8
MAX_SLEW_VERT = 1.0

# ── Output EMA ────────────────────────────────────────────────────────────────
OUT_ALPHA = 0.45

# ── Loss hysteresis ───────────────────────────────────────────────────────────
LOSS_GRACE = 0.4

# ── LiDAR follow distance (metres) ───────────────────────────────────────────
LIDAR_TARGET_DIST = 2.0   # desired distance from target in metres


class FollowEngine:
    def __init__(self, kp_yaw=0.35,   kd_yaw=0.25,
                       kp_fwd=0.20,   kd_fwd=0.18,
                       kp_vert=0.28,  kd_vert=0.20):

        self.follower   = DroneTargetFollower(kp_yaw, kd_yaw, kp_fwd, kd_fwd, kp_vert, kd_vert)
        self.enabled    = True
        self.velocities = (0.0, 0.0, 0.0)
        self.status     = "IDLE"
        self.lidar_enabled  = False   # set True at startup if LiDAR connected
        self._lidar_active  = False   # True when LiDAR is actually on-target this frame
        self.direction      = "STABLE"

        # ── Bbox EMA state ────────────────────────────────────────────────────
        self._smooth_bbox: Optional[Tuple[float,float,float,float]] = None

        # ── Slew rate state ───────────────────────────────────────────────────
        self._prev_yaw  = 0.0
        self._prev_fwd  = 0.0
        self._prev_vert = 0.0
        self._prev_t    = time.time()

        # ── Output EMA state ──────────────────────────────────────────────────
        self._out_yaw   = 0.0
        self._out_fwd   = 0.0
        self._out_vert  = 0.0

        # ── Loss hysteresis ───────────────────────────────────────────────────
        self._last_seen = 0.0   # timestamp of last valid target

    # ── Toggle ────────────────────────────────────────────────────────────────
    def toggle(self):
        self.enabled = not self.enabled
        self._reset_state()
        print(f"[Follow] {'ENABLED' if self.enabled else 'DISABLED'}")

    def _reset_state(self):
        self.follower.reset()
        self.velocities  = (0.0, 0.0, 0.0)
        self.status      = "IDLE"
        self._smooth_bbox = None
        self._prev_yaw   = self._prev_fwd = self._prev_vert = 0.0
        self._out_yaw    = self._out_fwd  = self._out_vert  = 0.0
        self._prev_t     = time.time()

    # ── Bbox EMA smoother ─────────────────────────────────────────────────────
    def _smooth(self, bbox: Tuple) -> Tuple[float,float,float,float]:
        """EMA smooth the raw bbox to kill jitter before PID sees it."""
        x1, y1, x2, y2 = bbox
        if self._smooth_bbox is None:
            self._smooth_bbox = (float(x1), float(y1), float(x2), float(y2))
            return self._smooth_bbox
        sx1, sy1, sx2, sy2 = self._smooth_bbox
        self._smooth_bbox = (
            sx1 + BBOX_ALPHA * (x1 - sx1),
            sy1 + BBOX_ALPHA * (y1 - sy1),
            sx2 + BBOX_ALPHA * (x2 - sx2),
            sy2 + BBOX_ALPHA * (y2 - sy2),
        )
        return self._smooth_bbox

    # ── Slew rate limiter ─────────────────────────────────────────────────────
    def _slew(self, target: float, prev: float, max_rate: float, dt: float) -> float:
        """Clamp how fast the output can change per second."""
        max_delta = max_rate * dt
        return prev + max(-max_delta, min(max_delta, target - prev))

    # ── Main update ───────────────────────────────────────────────────────────
    def update(self, target: Optional[Dict],
               frame_w: int, frame_h: int,
               sensor_data: Optional[Dict] = None) -> Tuple[float, float, float]:

        now = time.time()
        dt  = max(now - self._prev_t, 0.001)
        self._prev_t = now

        # ── No target ─────────────────────────────────────────────────────────
        if not self.enabled or target is None:
            if now - self._last_seen > LOSS_GRACE:
                self._out_yaw  = self._slew(0.0, self._out_yaw,  MAX_SLEW_YAW,  dt)
                self._out_fwd  = self._slew(0.0, self._out_fwd,  MAX_SLEW_FWD,  dt)
                self._out_vert = self._slew(0.0, self._out_vert, MAX_SLEW_VERT, dt)
                if abs(self._out_yaw) < 0.01 and abs(self._out_fwd) < 0.01:
                    self._reset_state()
            self.status     = "LOST" if self.enabled else "PAUSED"
            self.velocities = (self._out_yaw, self._out_fwd, self._out_vert)
            return self.velocities

        self._last_seen = now

        # ── Smooth bbox ───────────────────────────────────────────────────────
        sx1, sy1, sx2, sy2 = self._smooth(target['bbox'])
        smooth_bbox = (int(sx1), int(sy1), int(sx2), int(sy2))

        # ── Error calculation ─────────────────────────────────────────────────
        tcx = (sx1 + sx2) / 2
        tcy = (sy1 + sy2) / 2
        err_x = (tcx - frame_w / 2) / (frame_w / 2)
        err_y = (tcy - frame_h / 2) / (frame_h / 2)

        # ── Forward error: LiDAR (validated) or bbox area (fallback) ──────────
        self._lidar_active = False
        if self.lidar_enabled and sensor_data:
            lidar_dist = sensor_data.get("lidar_dist", -1.0)
            lidar_ok   = sensor_data.get("lidar_ok",   False)
            frame_cx, frame_cy = frame_w / 2, frame_h / 2
            on_target = (sx1 <= frame_cx <= sx2 and sy1 <= frame_cy <= sy2)
            if lidar_ok and lidar_dist > 0 and on_target:
                err_dist = (lidar_dist - LIDAR_TARGET_DIST) / LIDAR_TARGET_DIST
                err_dist = max(-1.0, min(1.0, err_dist))
                self._lidar_active = True
            else:
                t_area   = (sx2 - sx1) * (sy2 - sy1)
                err_dist = 0.15 - (t_area / (frame_w * frame_h))
        else:
            t_area   = (sx2 - sx1) * (sy2 - sy1)
            err_dist = 0.15 - (t_area / (frame_w * frame_h))

        # ── Per-axis dead zones ───────────────────────────────────────────────
        if abs(err_x)    < DEADZONE_YAW:  err_x    = 0.0
        if abs(err_y)    < DEADZONE_VERT: err_y    = 0.0
        if abs(err_dist) < DEADZONE_DIST: err_dist = 0.0

        centered = (err_x == 0.0 and err_y == 0.0 and err_dist == 0.0)
        if centered:
            self.status = "CENTERED"
        elif self._lidar_active:
            self.status = "FOLLOWING (LiDAR)"
        else:
            self.status = "FOLLOWING"

        # ── PID compute ───────────────────────────────────────────────────────
        raw_yaw, raw_fwd, raw_vert = self.follower.compute_velocities(
            smooth_bbox, frame_w, frame_h
        )

        # ── Adaptive scaling (from DroneVisionAI) ─────────────────────────────
        # Scale output by error magnitude — large errors get bigger corrections
        dx_px = tcx - frame_w / 2
        dy_px = tcy - frame_h / 2
        error_mag = (dx_px**2 + dy_px**2) ** 0.5
        scale = min(1.5, max(0.5, error_mag / (frame_w * 0.3)))
        raw_yaw  *= scale
        raw_vert *= scale

        # ── Direction label ───────────────────────────────────────────────────
        if centered:
            self.direction = "STABLE"
        elif abs(dx_px) > abs(dy_px):
            self.direction = "RIGHT" if dx_px > 0 else "LEFT"
        else:
            self.direction = "DOWN" if dy_px > 0 else "UP"

        # ── Slew rate limit ───────────────────────────────────────────────────
        slewed_yaw  = self._slew(raw_yaw,  self._prev_yaw,  MAX_SLEW_YAW,  dt)
        slewed_fwd  = self._slew(raw_fwd,  self._prev_fwd,  MAX_SLEW_FWD,  dt)
        slewed_vert = self._slew(raw_vert, self._prev_vert, MAX_SLEW_VERT, dt)

        self._prev_yaw  = slewed_yaw
        self._prev_fwd  = slewed_fwd
        self._prev_vert = slewed_vert

        # ── Final output EMA ──────────────────────────────────────────────────
        self._out_yaw  += OUT_ALPHA * (slewed_yaw  - self._out_yaw)
        self._out_fwd  += OUT_ALPHA * (slewed_fwd  - self._out_fwd)
        self._out_vert += OUT_ALPHA * (slewed_vert - self._out_vert)

        self.velocities = (self._out_yaw, self._out_fwd, self._out_vert)
        return self.velocities

    # ── HUD ───────────────────────────────────────────────────────────────────
    def draw_hud(self, frame: np.ndarray, target: Optional[Dict]) -> np.ndarray:
        h, w   = frame.shape[:2]
        cx, cy = w // 2, h // 2
        yaw, fwd, vert = self.velocities

        cv2.rectangle(frame, (0, h - 90), (w, h), (20, 20, 20), -1)

        mode_col = (0, 255, 100) if self.enabled else (100, 100, 100)
        cv2.putText(frame, f"FOLLOW: {'ON' if self.enabled else 'OFF'}  [F]",
                    (10, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_col, 2)

        status_colors = {
            "FOLLOWING": (0, 200, 255), "CENTERED": (0, 255, 0),
            "LOST": (0, 0, 255), "PAUSED": (150, 150, 150), "IDLE": (150, 150, 150),
        }
        cv2.putText(frame, f"Status: {self.status}",
                    (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    status_colors.get(self.status, (255, 255, 255)), 2)

        if not self.enabled or target is None:
            return frame

        bx = 10
        for name, val, col in [("YAW", yaw, (255,180,0)),
                                ("FWD", fwd, (0,220,255)),
                                ("VERT", vert, (180,0,255))]:
            cv2.putText(frame, f"{name}:{val:+.2f}", (bx, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            bx += 130

        # Direction arrow
        x1, y1, x2, y2 = target['bbox']
        tx, ty = int((x1+x2)/2), int((y1+y2)/2)
        dx, dy = tx - cx, ty - cy
        length = (dx**2 + dy**2) ** 0.5
        if length > 5:
            scale = min(80.0 / length, 1.0)
            cv2.arrowedLine(frame, (cx, cy),
                            (int(cx + dx*scale), int(cy + dy*scale)),
                            (0, 200, 255), 2, tipLength=0.3)
        return frame
