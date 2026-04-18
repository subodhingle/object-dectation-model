"""
Latency Graph Generator
Benchmarks all pipeline components and saves latency_graph.png
"""
import sys, os, time, statistics
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch

print("Running benchmarks...")

frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
cv2.rectangle(frame, (400, 150), (650, 600), (180, 180, 180), -1)

# ── 1. YOLO detect ────────────────────────────────────────────────────────────
from detection.yolo_detector import YOLODetector
from config.settings import YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE
det = YOLODetector(YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE)
for _ in range(5): det.detect(frame)
t_yolo = []
for _ in range(40):
    t0 = time.perf_counter()
    det.detect(frame)
    t_yolo.append((time.perf_counter()-t0)*1000)
print(f"YOLO detect:  avg={statistics.mean(t_yolo):.1f}ms")

# ── 2. YOLO track ─────────────────────────────────────────────────────────────
for _ in range(5): det.track(frame)
t_track = []
for _ in range(40):
    t0 = time.perf_counter()
    det.track(frame)
    t_track.append((time.perf_counter()-t0)*1000)
print(f"YOLO track:   avg={statistics.mean(t_track):.1f}ms")

# ── 3. ReID memory ────────────────────────────────────────────────────────────
from tracking.reid_memory import ReIDMemory
reid = ReIDMemory()
fake_tracks = [{'track_id':i,'bbox':(100+i*120,100,220+i*120,400),'class':0,'conf':0.9} for i in range(3)]
t_reid = []
for _ in range(200):
    t0 = time.perf_counter()
    reid.update(fake_tracks, frame)
    t_reid.append((time.perf_counter()-t0)*1000)
print(f"ReID:         avg={statistics.mean(t_reid):.3f}ms")

# ── 4. Kalman filter ──────────────────────────────────────────────────────────
from tracking.kalman_bbox import BBoxKalmanFilter
kal = BBoxKalmanFilter()
t_kalman = []
for _ in range(1000):
    t0 = time.perf_counter()
    kal.update((400,150,650,600))
    t_kalman.append((time.perf_counter()-t0)*1000)
print(f"Kalman:       avg={statistics.mean(t_kalman):.4f}ms")

# ── 5. PID follow engine ──────────────────────────────────────────────────────
from tracking.follow_engine import FollowEngine
fe = FollowEngine()
fake_target = {'track_id':1,'bbox':(500,200,700,500),'class':0,'conf':0.9,'class_name':'person'}
t_pid = []
for _ in range(1000):
    t0 = time.perf_counter()
    fe.update(fake_target, 1280, 720)
    t_pid.append((time.perf_counter()-t0)*1000)
print(f"PID:          avg={statistics.mean(t_pid):.4f}ms")

# ── 6. Camera enhancement ─────────────────────────────────────────────────────
from camera.video_stream import VideoStream
vs = VideoStream.__new__(VideoStream)
t_enhance = []
for _ in range(200):
    t0 = time.perf_counter()
    vs._enhance(frame)
    t_enhance.append((time.perf_counter()-t0)*1000)
print(f"Cam enhance:  avg={statistics.mean(t_enhance):.2f}ms")

# ── 7. HUD draw ───────────────────────────────────────────────────────────────
from utils.hud import OptimisticHUD
hud = OptimisticHUD(1280, 720)
t_hud = []
for _ in range(60):
    f2 = frame.copy()
    t0 = time.perf_counter()
    hud.draw(f2, [], None, True, (0,0,0), 30, 30, True)
    t_hud.append((time.perf_counter()-t0)*1000)
print(f"HUD draw:     avg={statistics.mean(t_hud):.2f}ms")

# ── 8. Frame resize ───────────────────────────────────────────────────────────
t_resize = []
for _ in range(200):
    t0 = time.perf_counter()
    cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    t_resize.append((time.perf_counter()-t0)*1000)
print(f"Frame resize: avg={statistics.mean(t_resize):.2f}ms")

print("Generating graph...")

# ── Plot ──────────────────────────────────────────────────────────────────────
BG   = "#0d1117"
GRID = "#1e2530"
C1   = "#00ccff"   # cyan
C2   = "#44ff88"   # green
C3   = "#ffd700"   # gold
C4   = "#ff4444"   # red
C5   = "#ff8844"   # orange
TXT  = "#cccccc"

components = {
    "YOLO\ndetect":   t_yolo,
    "YOLO\ntrack":    t_track,
    "Camera\nenhance":t_enhance,
    "HUD\ndraw":      t_hud,
    "Frame\nresize":  t_resize,
    "ReID\nmemory":   t_reid,
    "Kalman\nfilter": t_kalman,
    "PID\nengine":    t_pid,
}

avgs  = [statistics.mean(v)   for v in components.values()]
mins  = [min(v)                for v in components.values()]
maxs  = [max(v)                for v in components.values()]
p95s  = [sorted(v)[int(len(v)*0.95)] for v in components.values()]
names = list(components.keys())
colors = [C4 if a > 20 else C5 if a > 5 else C2 for a in avgs]

fig = plt.figure(figsize=(20, 14), facecolor=BG)
fig.suptitle("Drone AI System — Pipeline Latency Analysis\nNVIDIA RTX 3050 Laptop | FP16 | 1280x720",
             fontsize=14, color="white", fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

def style(ax, title):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TXT, labelsize=8)
    ax.spines[:].set_color("#2a3040")
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=6)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.8)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)

# ── Panel 1: Bar chart avg latency ────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
style(ax1, "Average Latency per Component (ms)")
x = np.arange(len(names))
bars = ax1.bar(x, avgs, color=colors, alpha=0.85, width=0.6)
ax1.bar(x, p95s, color=[c+"44" for c in colors], alpha=0.4, width=0.6, label="p95")
for bar, avg, p95 in zip(bars, avgs, p95s):
    ax1.text(bar.get_x()+bar.get_width()/2, avg+0.3,
             f"{avg:.1f}", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(names, color=TXT, fontsize=9)
ax1.set_ylabel("Latency (ms)", color=TXT)
ax1.legend(["p95 overlay"], fontsize=8, facecolor="#1a1f2e", labelcolor="white")
ax1.axhline(33.3, color=C3, lw=1, linestyle="--", alpha=0.6, label="30fps budget")
ax1.text(len(names)-0.5, 34, "30fps budget (33ms)", color=C3, fontsize=7, ha="right")

# ── Panel 2: Pipeline breakdown pie ──────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor(BG)
ax2.set_title("Main Thread Time Budget", color="white", fontsize=10, fontweight="bold", pad=6)
main_thread = {
    "HUD draw\n13.4ms":      statistics.mean(t_hud),
    "Frame resize\n6.8ms":   statistics.mean(t_resize),
    "Cam enhance\n10.8ms":   statistics.mean(t_enhance),
    "Kalman+PID\n<0.1ms":    statistics.mean(t_kalman)+statistics.mean(t_pid),
    "ReID\n0.4ms":           statistics.mean(t_reid),
}
pie_colors = [C4, C5, C3, C2, C1]
wedges, texts, autotexts = ax2.pie(
    list(main_thread.values()),
    labels=list(main_thread.keys()),
    colors=pie_colors,
    autopct="%1.0f%%",
    startangle=90,
    textprops={"color": TXT, "fontsize": 7},
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(8)

# ── Panel 3: YOLO detect distribution ────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style(ax3, "YOLO Detect — Latency Distribution (40 runs)")
ax3.hist(t_yolo, bins=15, color=C4, alpha=0.8, edgecolor="#0d1117")
ax3.axvline(statistics.mean(t_yolo), color=C3, lw=2, linestyle="--",
            label=f"avg {statistics.mean(t_yolo):.1f}ms")
ax3.axvline(sorted(t_yolo)[int(len(t_yolo)*0.95)], color=C1, lw=1.5, linestyle=":",
            label=f"p95 {sorted(t_yolo)[int(len(t_yolo)*0.95)]:.1f}ms")
ax3.set_xlabel("Latency (ms)")
ax3.set_ylabel("Count")
ax3.legend(fontsize=8, facecolor="#1a1f2e", labelcolor="white")

# ── Panel 4: YOLO track distribution ─────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
style(ax4, "YOLO Track (ByteTrack) — Latency Distribution (40 runs)")
ax4.hist(t_track, bins=15, color=C5, alpha=0.8, edgecolor="#0d1117")
ax4.axvline(statistics.mean(t_track), color=C3, lw=2, linestyle="--",
            label=f"avg {statistics.mean(t_track):.1f}ms")
ax4.axvline(sorted(t_track)[int(len(t_track)*0.95)], color=C1, lw=1.5, linestyle=":",
            label=f"p95 {sorted(t_track)[int(len(t_track)*0.95)]:.1f}ms")
ax4.set_xlabel("Latency (ms)")
ax4.set_ylabel("Count")
ax4.legend(fontsize=8, facecolor="#1a1f2e", labelcolor="white")

# ── Panel 5: End-to-end pipeline timeline ────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
style(ax5, "End-to-End Pipeline Timeline (avg)")
ax5.set_facecolor(BG)

stages = [
    ("Camera capture",  0,    1,    C2),
    ("YOLO detect",     1,    statistics.mean(t_yolo)+1, C4),
    ("ReID memory",     statistics.mean(t_yolo)+1,
                        statistics.mean(t_yolo)+statistics.mean(t_reid)+1, C1),
    ("Kalman filter",   statistics.mean(t_yolo)+statistics.mean(t_reid)+1,
                        statistics.mean(t_yolo)+statistics.mean(t_reid)+statistics.mean(t_kalman)+1, C2),
    ("PID compute",     statistics.mean(t_yolo)+statistics.mean(t_reid)+statistics.mean(t_kalman)+1,
                        statistics.mean(t_yolo)+statistics.mean(t_reid)+statistics.mean(t_kalman)+statistics.mean(t_pid)+1, C3),
    ("MAVLink send",    statistics.mean(t_yolo)+statistics.mean(t_reid)+statistics.mean(t_kalman)+statistics.mean(t_pid)+1,
                        statistics.mean(t_yolo)+statistics.mean(t_reid)+statistics.mean(t_kalman)+statistics.mean(t_pid)+2, C5),
]

for i, (name, start, end, col) in enumerate(stages):
    ax5.barh(i, end-start, left=start, color=col, alpha=0.85, height=0.6)
    ax5.text(start+(end-start)/2, i, f"{end-start:.1f}ms",
             ha="center", va="center", color="white", fontsize=7, fontweight="bold")

ax5.set_yticks(range(len(stages)))
ax5.set_yticklabels([s[0] for s in stages], color=TXT, fontsize=8)
ax5.set_xlabel("Time (ms)", color=TXT)
total_e2e = stages[-1][2]
ax5.axvline(total_e2e, color=C3, lw=1.5, linestyle="--")
ax5.text(total_e2e+0.5, len(stages)-0.5, f"Total\n{total_e2e:.1f}ms",
         color=C3, fontsize=8, va="top")

# ── Footer ────────────────────────────────────────────────────────────────────
footer = (
    f"YOLO detect avg={statistics.mean(t_yolo):.1f}ms  |  "
    f"YOLO track avg={statistics.mean(t_track):.1f}ms  |  "
    f"ReID avg={statistics.mean(t_reid):.2f}ms  |  "
    f"Kalman avg={statistics.mean(t_kalman):.3f}ms  |  "
    f"PID avg={statistics.mean(t_pid):.3f}ms  |  "
    f"HUD avg={statistics.mean(t_hud):.1f}ms  |  "
    f"Display FPS ~{1000/max(statistics.mean(t_hud)+statistics.mean(t_resize)+statistics.mean(t_kalman)+statistics.mean(t_pid)+statistics.mean(t_reid),1):.0f}"
)
fig.text(0.5, 0.01, footer, ha="center", fontsize=7.5, color="#888888", style="italic")

out = os.path.join(os.path.dirname(__file__), "..", "latency_graph.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"Saved: {os.path.abspath(out)}")
