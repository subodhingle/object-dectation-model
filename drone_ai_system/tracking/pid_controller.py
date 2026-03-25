"""
PID controller for drone target following — anti-oscillation tuned.

Anti-oscillation techniques applied:
  1. Derivative low-pass filter (N=10) — smooths noisy bbox derivative
  2. Integral windup clamp — prevents slow drift accumulation
  3. Output low-pass filter (alpha=0.35) — smooths velocity commands
  4. Retuned gains — higher Kd relative to Kp for better damping
"""
import time
from typing import Tuple


class PIDController:
    def __init__(self, kp: float, kd: float, ki: float = 0.0,
                 output_limit: float = 1.0,
                 integral_limit: float = 0.3,
                 derivative_filter_n: float = 10.0,
                 output_filter_alpha: float = 0.35):
        self.kp = kp
        self.kd = kd
        self.ki = ki

        self.output_limit        = output_limit
        self.integral_limit      = integral_limit      # anti-windup clamp
        self.derivative_filter_n = derivative_filter_n # low-pass N coefficient
        self.output_filter_alpha = output_filter_alpha # EMA smoothing (0=frozen, 1=raw)

        self.prev_error      = 0.0
        self.integral        = 0.0
        self._filtered_deriv = 0.0   # low-pass filtered derivative state
        self._filtered_out   = 0.0   # EMA smoothed output state
        self.prev_time       = time.time()

    def compute(self, error: float) -> float:
        now = time.time()
        dt  = max(now - self.prev_time, 0.001)   # floor at 1ms

        # ── P term ────────────────────────────────────────────────────────────
        p_term = self.kp * error

        # ── D term with low-pass filter ───────────────────────────────────────
        # Standard filtered derivative: D_f = N*(e - e_prev) / (1 + N*dt) * Kd
        # Prevents high-frequency bbox noise from amplifying into large D spikes
        raw_deriv = (error - self.prev_error) / dt
        alpha_d   = self.derivative_filter_n * dt / (1.0 + self.derivative_filter_n * dt)
        self._filtered_deriv += alpha_d * (raw_deriv - self._filtered_deriv)
        d_term = self.kd * self._filtered_deriv

        # ── I term with anti-windup clamp ─────────────────────────────────────
        self.integral += error * dt
        self.integral  = max(-self.integral_limit,
                             min(self.integral_limit, self.integral))
        i_term = self.ki * self.integral

        # ── Raw output ────────────────────────────────────────────────────────
        raw_out = p_term + d_term + i_term
        raw_out = max(-self.output_limit, min(self.output_limit, raw_out))

        # ── Output EMA low-pass filter ────────────────────────────────────────
        # Smooths velocity commands — prevents frame-to-frame jumps
        self._filtered_out += self.output_filter_alpha * (raw_out - self._filtered_out)

        self.prev_error = error
        self.prev_time  = now
        return self._filtered_out

    def reset(self):
        self.prev_error      = 0.0
        self.integral        = 0.0
        self._filtered_deriv = 0.0
        self._filtered_out   = 0.0
        self.prev_time       = time.time()


class DroneTargetFollower:
    """
    3-axis PID follower — yaw, forward, vertical.

    Gain rationale (anti-oscillation):
      Yaw   : Kp=0.35 Kd=0.25  — high Kd/Kp ratio damps yaw swing
      Fwd   : Kp=0.20 Kd=0.18  — conservative fwd, slow approach
      Vert  : Kp=0.28 Kd=0.20  — moderate vertical response
      Ki=0.01 on all axes — tiny integral to correct steady-state offset
                             without causing windup drift
    """
    def __init__(self, kp_yaw=0.35,   kd_yaw=0.25,
                       kp_forward=0.20, kd_forward=0.18,
                       kp_vertical=0.28, kd_vertical=0.20):

        self.pid_yaw = PIDController(
            kp=kp_yaw, kd=kd_yaw, ki=0.01,
            output_limit=0.8,        # cap yaw at 80% — prevents spin overshoot
            integral_limit=0.2,
            derivative_filter_n=8.0,
            output_filter_alpha=0.30,
        )
        self.pid_forward = PIDController(
            kp=kp_forward, kd=kd_forward, ki=0.008,
            output_limit=0.6,        # cap fwd at 60% — slow safe approach
            integral_limit=0.15,
            derivative_filter_n=6.0,
            output_filter_alpha=0.25,
        )
        self.pid_vertical = PIDController(
            kp=kp_vertical, kd=kd_vertical, ki=0.01,
            output_limit=0.7,
            integral_limit=0.2,
            derivative_filter_n=8.0,
            output_filter_alpha=0.30,
        )

    def compute_velocities(self, target_bbox: Tuple[int, int, int, int],
                           frame_width: int, frame_height: int) -> Tuple[float, float, float]:
        """
        Returns (yaw_vel, forward_vel, vertical_vel) — all smoothed and clamped.
        """
        x1, y1, x2, y2 = target_bbox

        # Normalised error: -1.0 (left/top) to +1.0 (right/bottom)
        error_x = ((x1 + x2) / 2 - frame_width  / 2) / (frame_width  / 2)
        error_y = ((y1 + y2) / 2 - frame_height / 2) / (frame_height / 2)

        # Area-based distance error — desired bbox = 15% of frame area
        target_area = (x2 - x1) * (y2 - y1)
        frame_area  = frame_width * frame_height
        error_dist  = 0.15 - (target_area / frame_area)

        yaw_vel      = self.pid_yaw.compute(error_x)
        forward_vel  = self.pid_forward.compute(error_dist)
        vertical_vel = -self.pid_vertical.compute(error_y)

        return yaw_vel, forward_vel, vertical_vel

    def reset(self):
        self.pid_yaw.reset()
        self.pid_forward.reset()
        self.pid_vertical.reset()
