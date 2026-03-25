"""
Follow Engine — anti-oscillation tuned.

Oscillation sources addressed:
  1. Bbox jitter       — EMA smoothing on raw bbox before PID sees it
  2. Dead zone         — expanded + per-axis, no command near center
  3. Velocity ramping  — max slew rate limits how fast output can change
  4. Output smoothing  — final EMA on velocity output before sending
  5. Loss hysteresis   — brief grace period before declaring target lost
                         prevents rapid lock/unlock flicker
"""
import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict
from tracking.pid_controller import DroneTargetFollower

# ── Dead zones (fraction of frame) ───────────────────────────────────────────
DEADZONE_YAW  = 0.10   # ±10% horizontal — no yaw command
DEADZONE_VERT = 0.10   # ±10% vertical   — no throttle command
DEADZONE_DIST = 0.03   # ±3% area error  — no forward command

# ── Bbox EMA smoothing ────────────────────────────────────────────────────────
BBOX_ALPHA = 0.4       # 0=frozen, 1=raw — lower = smoother but more lag

# ── Velocity slew rate (max change per second) ────────────────────────────────
MAX_SLEW_YAW  = 1.2    # units/s
MAX_SLEW_FWD  = 0.8    # units/s — forward is slowest to prevent overshoot
MAX_SLEW_VERT = 1.0    # units/s

# ── Output EMA ────────────────────────────────────────────────────────────────
OUT_ALPHA = 0.45       # final smoothing on velocity output

# ── Loss hysteresis ───────────────────────────────────────────────────────────
LOSS_GRACE = 0.4       # seconds before declaring target lost


class FollowEngine:
    def __init__(self, kp_yaw=0.35,   kd_yaw=0.25,
                       kp_fwd=0.20,   kd_fwd=0.18,
                       kp_vert=0.28,  kd_vert=0.20):

        self.follower   = DroneTargetFollower(kp_yaw, kd_yaw, kp_fwd, kd_fwd, kp_vert, kd_vert)
        self.enabled    = True
        self.velocities = (0.0, 0.0, 0.0)
        self.status     = "IDLE"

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
               frame_w: int, frame_h: int) -> Tuple[float, float, float]:

        now = time.time()
        dt  = max(now - self._prev_t, 0.001)
        self._prev_t = now

        # ── No target ─────────────────────────────────────────────────────────
        if not self.enabled or target is None:
            # Grace period — ramp to zero instead of instant cut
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
        err_x    = (tcx - frame_w / 2) / (frame_w / 2)
        err_y    = (tcy - frame_h / 2) / (frame_h / 2)
        t_area   = (sx2 - sx1) * (sy2 - sy1)
        err_dist = 0.15 - (t_area / (frame_w * frame_h))

        # ── Per-axis dead zones ───────────────────────────────────────────────
        if abs(err_x)    < DEADZONE_YAW:  err_x    = 0.0
        if abs(err_y)    < DEADZONE_VERT: err_y    = 0.0
        if abs(err_dist) < DEADZONE_DIST: err_dist = 0.0

        centered = (err_x == 0.0 and err_y == 0.0 and err_dist == 0.0)
        self.status = "CENTERED" if centered else "FOLLOWING"

        # ── PID compute (on smoothed, dead-zoned errors) ──────────────────────
        raw_yaw, raw_fwd, raw_vert = self.follower.compute_velocities(
            smooth_bbox, frame_w, frame_h
        )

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
