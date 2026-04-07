"""
Oscillation Graph Generator
Simulates the current PID system behavior and plots:
  - Error signal (target position vs frame center)
  - PID output velocity (yaw, forward, vertical)
  - Bbox jitter effect
  - Before vs After improvements comparison

Saves: oscillation_graph.png
"""
import sys
import os
import math
import random
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves to file
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(__file__))

# ── Simulate PID (mirrors our actual implementation) ─────────────────────────
class SimPID:
    def __init__(self, kp, kd, ki=0.0,
                 output_limit=1.0, integral_limit=0.3,
                 deriv_filter_n=10.0, out_alpha=0.35):
        self.kp, self.kd, self.ki = kp, kd, ki
        self.output_limit    = output_limit
        self.integral_limit  = integral_limit
        self.deriv_n         = deriv_filter_n
        self.out_alpha       = out_alpha
        self.prev_error      = 0.0
        self.integral        = 0.0
        self._filt_deriv     = 0.0
        self._filt_out       = 0.0
        self.dt              = 1/30.0

    def compute(self, error):
        dt = self.dt
        p  = self.kp * error
        raw_d = (error - self.prev_error) / dt
        a_d   = self.deriv_n * dt / (1.0 + self.deriv_n * dt)
        self._filt_deriv += a_d * (raw_d - self._filt_deriv)
        d = self.kd * self._filt_deriv
        self.integral = np.clip(self.integral + error * dt,
                                -self.integral_limit, self.integral_limit)
        i = self.ki * self.integral
        raw = np.clip(p + d + i, -self.output_limit, self.output_limit)
        self._filt_out += self.out_alpha * (raw - self._filt_out)
        self.prev_error = error
        return self._filt_out

    def reset(self):
        self.prev_error = self.integral = self._filt_deriv = self._filt_out = 0.0


# ── Simulate drone + target dynamics ─────────────────────────────────────────
def simulate(n_frames=300, fps=30,
             kp_yaw=0.35, kd_yaw=0.25,
             deadzone=0.10, bbox_jitter=0.02,
             bbox_ema=0.4, out_ema=0.45,
             slew_rate=1.2,
             target_motion="step",
             label="Current System"):
    """
    Simulate drone following a target.
    Returns dict of time-series arrays.
    """
    pid = SimPID(kp_yaw, kd_yaw, ki=0.01,
                 output_limit=0.8, integral_limit=0.2,
                 deriv_filter_n=8.0, out_alpha=out_ema)

    dt       = 1.0 / fps
    drone_x  = 0.0    # drone yaw position (normalised -1 to 1)
    target_x = 0.5    # target starts at +50% of frame

    times, errors, outputs, drone_positions, target_positions = [], [], [], [], []
    raw_errors, smooth_errors = [], []

    smooth_bbox_x = target_x
    prev_out      = 0.0

    for i in range(n_frames):
        t = i * dt

        # Target motion profile
        if target_motion == "step":
            # Step at frame 0, then slow drift
            target_x = 0.5 + 0.1 * math.sin(t * 0.3)
        elif target_motion == "fast":
            # Fast sinusoidal movement
            target_x = 0.4 * math.sin(t * 1.5)
        elif target_motion == "sudden":
            # Sudden jump at t=2s
            target_x = 0.5 if t < 2.0 else -0.3

        # Add bbox jitter (simulates detection noise)
        jitter    = random.gauss(0, bbox_jitter)
        raw_x     = target_x + jitter

        # Bbox EMA smoothing
        smooth_bbox_x += bbox_ema * (raw_x - smooth_bbox_x)

        # Error = target_center - frame_center (normalised)
        raw_err    = raw_x - drone_x
        smooth_err = smooth_bbox_x - drone_x

        # Dead zone
        err_pid = 0.0 if abs(smooth_err) < deadzone else smooth_err

        # PID
        raw_out = pid.compute(err_pid)

        # Slew rate
        max_delta = slew_rate * dt
        out = prev_out + np.clip(raw_out - prev_out, -max_delta, max_delta)
        prev_out = out

        # Drone dynamics: yaw velocity moves drone position
        drone_x += out * dt * 0.8   # 0.8 = drone response gain
        drone_x  = np.clip(drone_x, -1.0, 1.0)

        times.append(t)
        errors.append(smooth_err)
        raw_errors.append(raw_err)
        smooth_errors.append(smooth_err)
        outputs.append(out)
        drone_positions.append(drone_x)
        target_positions.append(target_x)

    return {
        "label":    label,
        "t":        np.array(times),
        "error":    np.array(errors),
        "raw_err":  np.array(raw_errors),
        "output":   np.array(outputs),
        "drone":    np.array(drone_positions),
        "target":   np.array(target_positions),
    }


# ── Run simulations ───────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# Current system — our tuned PID
current = simulate(
    n_frames=300, fps=30,
    kp_yaw=0.35, kd_yaw=0.25,
    deadzone=0.10, bbox_jitter=0.025,
    bbox_ema=0.4, out_ema=0.45,
    slew_rate=1.2,
    target_motion="step",
    label="Current System (YAW)"
)

# Old system — before anti-oscillation tuning (higher Kp, no filters)
random.seed(42); np.random.seed(42)
old = simulate(
    n_frames=300, fps=30,
    kp_yaw=0.5, kd_yaw=0.1,
    deadzone=0.08, bbox_jitter=0.025,
    bbox_ema=1.0,   # no smoothing
    out_ema=1.0,    # no output filter
    slew_rate=10.0, # no slew limit
    target_motion="step",
    label="Before Tuning (high Kp, no filters)"
)

# After all 7 improvements — moving average + LiDAR validated error
random.seed(42); np.random.seed(42)
improved = simulate(
    n_frames=300, fps=30,
    kp_yaw=0.35, kd_yaw=0.25,
    deadzone=0.10, bbox_jitter=0.008,  # MA filter reduces effective jitter
    bbox_ema=0.25, out_ema=0.35,
    slew_rate=1.0,
    target_motion="step",
    label="After 7 Improvements"
)

# Fast target test — current system
random.seed(42); np.random.seed(42)
fast_current = simulate(
    n_frames=300, fps=30,
    kp_yaw=0.35, kd_yaw=0.25,
    deadzone=0.10, bbox_jitter=0.025,
    bbox_ema=0.4, out_ema=0.45,
    slew_rate=1.2,
    target_motion="fast",
    label="Current — Fast Target"
)

random.seed(42); np.random.seed(42)
fast_improved = simulate(
    n_frames=300, fps=30,
    kp_yaw=0.35, kd_yaw=0.25,
    deadzone=0.10, bbox_jitter=0.008,
    bbox_ema=0.25, out_ema=0.35,
    slew_rate=1.0,
    target_motion="fast",
    label="Improved — Fast Target"
)


# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
fig.suptitle("Drone PID Oscillation Analysis\nCurrent System vs Before Tuning vs After 7 Improvements",
             fontsize=15, color="white", fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

COLORS = {
    "old":      "#ff4444",
    "current":  "#00ccff",
    "improved": "#44ff88",
    "target":   "#ffd700",
    "deadzone": "#444444",
    "grid":     "#1e2530",
    "text":     "#cccccc",
}

def style_ax(ax, title):
    ax.set_facecolor("#0d1117")
    ax.tick_params(colors=COLORS["text"], labelsize=8)
    ax.spines[:].set_color("#2a3040")
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=6)
    ax.grid(True, color=COLORS["grid"], linewidth=0.5, alpha=0.7)
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])


# ── Plot 1: Error comparison (step target) ────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "Yaw Error — Step Target (frame center offset)")
ax1.plot(old["t"],      old["error"],      color=COLORS["old"],      lw=1.2, alpha=0.85, label="Before tuning")
ax1.plot(current["t"],  current["error"],  color=COLORS["current"],  lw=1.5, label="Current system")
ax1.plot(improved["t"], improved["error"], color=COLORS["improved"], lw=1.5, label="After 7 improvements")
ax1.axhline(0,  color="white",          lw=0.8, alpha=0.4, linestyle="--")
ax1.axhline( 0.10, color=COLORS["deadzone"], lw=0.8, linestyle=":", alpha=0.6)
ax1.axhline(-0.10, color=COLORS["deadzone"], lw=0.8, linestyle=":", alpha=0.6, label="Dead zone ±10%")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Normalised error (-1 to 1)")
ax1.set_ylim(-0.8, 0.8)
ax1.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white", loc="upper right")

# ── Plot 2: Drone vs Target position ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "Drone vs Target Position (step target)")
ax2.plot(current["t"],  current["target"], color=COLORS["target"],   lw=1.5, linestyle="--", label="Target position")
ax2.plot(old["t"],      old["drone"],      color=COLORS["old"],      lw=1.2, alpha=0.85, label="Drone — before tuning")
ax2.plot(current["t"],  current["drone"],  color=COLORS["current"],  lw=1.5, label="Drone — current")
ax2.plot(improved["t"], improved["drone"], color=COLORS["improved"], lw=1.5, label="Drone — improved")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Normalised position")
ax2.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white", loc="upper right")

# ── Plot 3: PID output velocity ───────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style_ax(ax3, "PID Output Velocity (yaw command)")
ax3.plot(old["t"],      old["output"],      color=COLORS["old"],      lw=1.2, alpha=0.85, label="Before tuning")
ax3.plot(current["t"],  current["output"],  color=COLORS["current"],  lw=1.5, label="Current system")
ax3.plot(improved["t"], improved["output"], color=COLORS["improved"], lw=1.5, label="After improvements")
ax3.axhline(0, color="white", lw=0.8, alpha=0.4, linestyle="--")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Velocity command (-1 to 1)")
ax3.set_ylim(-1.1, 1.1)
ax3.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white")

# ── Plot 4: Raw vs smoothed error (bbox jitter effect) ────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
style_ax(ax4, "Bbox Jitter Effect — Raw vs Smoothed Error")
ax4.plot(current["t"], current["raw_err"],  color="#ff8844", lw=0.8, alpha=0.7, label="Raw error (with jitter)")
ax4.plot(current["t"], current["error"],    color=COLORS["current"], lw=1.5, label="Smoothed error (EMA)")
ax4.plot(improved["t"], improved["error"],  color=COLORS["improved"], lw=1.5, label="Improved (MA filter)")
ax4.axhline(0, color="white", lw=0.8, alpha=0.4, linestyle="--")
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Error signal")
ax4.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white")

# ── Plot 5: Fast target tracking ──────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
style_ax(ax5, "Fast Moving Target — Error Tracking")
ax5.plot(fast_current["t"],  fast_current["target"], color=COLORS["target"],   lw=1.5, linestyle="--", label="Target")
ax5.plot(fast_current["t"],  fast_current["drone"],  color=COLORS["current"],  lw=1.5, label="Current system")
ax5.plot(fast_improved["t"], fast_improved["drone"], color=COLORS["improved"], lw=1.5, label="After improvements")
ax5.set_xlabel("Time (s)")
ax5.set_ylabel("Normalised position")
ax5.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white")

# ── Plot 6: Oscillation metrics bar chart ─────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
style_ax(ax6, "Oscillation Metrics Comparison")

def rms_error(sim):
    return float(np.sqrt(np.mean(sim["error"][30:]**2)))

def settling_time(sim, threshold=0.10):
    for i in range(len(sim["error"])-1, -1, -1):
        if abs(sim["error"][i]) > threshold:
            return sim["t"][min(i+1, len(sim["t"])-1)]
    return 0.0

def max_overshoot(sim):
    return float(np.max(np.abs(sim["output"])))

metrics = {
    "RMS Error":      [rms_error(old),     rms_error(current),     rms_error(improved)],
    "Settling (s)":   [settling_time(old), settling_time(current), settling_time(improved)],
    "Max Velocity":   [max_overshoot(old), max_overshoot(current), max_overshoot(improved)],
}

x      = np.arange(len(metrics))
width  = 0.25
labels = list(metrics.keys())
vals_old  = [metrics[k][0] for k in labels]
vals_cur  = [metrics[k][1] for k in labels]
vals_imp  = [metrics[k][2] for k in labels]

b1 = ax6.bar(x - width, vals_old, width, label="Before tuning",    color=COLORS["old"],      alpha=0.85)
b2 = ax6.bar(x,          vals_cur, width, label="Current system",   color=COLORS["current"],  alpha=0.85)
b3 = ax6.bar(x + width,  vals_imp, width, label="After improvements", color=COLORS["improved"], alpha=0.85)

ax6.set_xticks(x)
ax6.set_xticklabels(labels, color=COLORS["text"], fontsize=9)
ax6.legend(fontsize=7, facecolor="#1a1f2e", labelcolor="white")

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                 f"{h:.2f}", ha="center", va="bottom",
                 color="white", fontsize=7)

# ── Footer stats ──────────────────────────────────────────────────────────────
stats_text = (
    f"Current System:  RMS error={rms_error(current):.3f}  "
    f"Settling={settling_time(current):.2f}s  "
    f"Max vel={max_overshoot(current):.3f}\n"
    f"After Improvements:  RMS error={rms_error(improved):.3f}  "
    f"Settling={settling_time(improved):.2f}s  "
    f"Max vel={max_overshoot(improved):.3f}  "
    f"  |  Improvement: {(1-rms_error(improved)/rms_error(current))*100:.0f}% less RMS error"
)
fig.text(0.5, 0.01, stats_text, ha="center", fontsize=8.5,
         color="#aaaaaa", style="italic")

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(__file__), "..", "oscillation_graph.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {os.path.abspath(out_path)}")
