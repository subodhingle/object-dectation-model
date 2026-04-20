"""
Optimistic Drone Operator HUD
Holographic, encouraging, gamified co-pilot interface.
Palette: cyan #00E5FF, soft green #69FF47, gold #FFD700, dark bg #0A0F1E
"""
import cv2
import numpy as np
import math
import time
from typing import List, Dict, Optional, Tuple

# ── Palette ───────────────────────────────────────────────────────────────────
CYAN   = (255, 229,   0)   # BGR
GREEN  = ( 71, 255, 105)
GOLD   = (  0, 215, 255)
WHITE  = (240, 240, 255)
DIM    = ( 80,  90, 100)
BG     = ( 14,  15,  10)   # near-black teal
PANEL  = ( 25,  30,  20)

# ── Class name lookup (COCO + VisDrone) ───────────────────────────────────────
_CLASS_NAMES = {
    # COCO (YOLOv8 pretrained)
    0:"person", 1:"bicycle", 2:"car", 3:"motorcycle", 4:"airplane",
    5:"bus", 6:"train", 7:"truck", 8:"boat", 9:"traffic light",
    10:"fire hydrant", 11:"stop sign", 14:"bird", 15:"cat", 16:"dog",
    # VisDrone fine-tuned (class IDs 0-9 remapped)
    # These overlap with COCO — VisDrone model uses its own ID space
}


def _alpha_blend(frame, overlay, alpha=0.7):
    """Blend overlay onto frame with alpha"""
    mask = overlay[:, :, 3:] / 255.0 if overlay.shape[2] == 4 else alpha
    return cv2.addWeighted(frame, 1 - alpha, overlay[:, :, :3], alpha, 0)


def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=1, alpha=0.5):
    """Draw a rounded rectangle with optional fill"""
    x1, y1 = pt1
    x2, y2 = pt2
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.rectangle(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.rectangle(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.ellipse(img, (cx, cy), (radius, radius), 0, 0, 0, color, thickness)


class PingEffect:
    """Green concentric circles burst on target lock"""
    def __init__(self):
        self.active   = False
        self.center   = (0, 0)
        self.start_t  = 0.0
        self.duration = 1.2   # seconds

    def trigger(self, center: Tuple[int, int]):
        self.active  = True
        self.center  = center
        self.start_t = time.time()

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame
        elapsed = time.time() - self.start_t
        if elapsed > self.duration:
            self.active = False
            return frame
        progress = elapsed / self.duration
        for i in range(4):
            phase   = (progress + i * 0.25) % 1.0
            radius  = int(phase * 120)
            alpha_v = int(255 * (1.0 - phase))
            if radius > 0 and alpha_v > 0:
                overlay = frame.copy()
                cv2.circle(overlay, self.center, radius, GREEN, 2)
                cv2.addWeighted(overlay, alpha_v / 255.0, frame,
                                1 - alpha_v / 255.0, 0, frame)
        # "Validated!" label
        fade = max(0.0, 1.0 - progress * 1.5)
        if fade > 0:
            cv2.putText(frame, "Validated!", (self.center[0] - 55, self.center[1] - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
        return frame


class SpinningReacquire:
    """Gentle spinning arc shown when target is lost"""
    def __init__(self):
        self.active = False
        self.center = (0, 0)

    def show(self, center: Tuple[int, int]):
        self.active = True
        self.center = center

    def hide(self):
        self.active = False

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame
        t     = time.time()
        angle = int((t * 200) % 360)
        cx, cy = self.center
        cv2.ellipse(frame, (cx, cy), (40, 40), angle, 0, 270, CYAN, 2)
        cv2.putText(frame, "Out of view. Reacquiring...",
                    (cx - 110, cy + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, CYAN, 1)
        return frame


class GoldenPath:
    """Shimmering dotted path on mini-map toward target"""
    def draw(self, frame: np.ndarray, drone_pos: Tuple[int, int],
             target_pos: Tuple[int, int], map_rect: Tuple) -> np.ndarray:
        mx, my, mw, mh = map_rect
        t = time.time()
        # Draw dashed golden line
        dx = target_pos[0] - drone_pos[0]
        dy = target_pos[1] - drone_pos[1]
        dist = max(1, math.hypot(dx, dy))
        steps = 12
        for i in range(steps):
            frac = i / steps
            # Shimmer: skip every other dot with time offset
            if int((frac * 10 + t * 4)) % 2 == 0:
                continue
            px = int(drone_pos[0] + dx * frac)
            py = int(drone_pos[1] + dy * frac)
            # Gold shimmer color
            shimmer = int(200 + 55 * math.sin(t * 6 + i))
            color = (0, shimmer, 255)
            cv2.circle(frame, (px, py), 3, color, -1)
        # Arrow tip
        cv2.arrowedLine(frame, drone_pos, target_pos, GOLD, 1, tipLength=0.2)
        return frame


class ProgressBar:
    """Side panel: blooming icons for each successful tag"""
    def __init__(self, max_tags: int = 10):
        self.max_tags  = max_tags
        self.tags      = 0
        self.bloom_t   = []   # timestamps of recent tags

    def add_tag(self):
        if self.tags < self.max_tags:
            self.tags += 1
            self.bloom_t.append(time.time())

    def draw(self, frame: np.ndarray, x: int, y: int) -> np.ndarray:
        """Draw vertical stack of bloom icons"""
        draw_rounded_rect(frame, (x - 5, y - 10),
                          (x + 35, y + self.max_tags * 28 + 10),
                          PANEL, radius=8, alpha=0.6)
        cv2.putText(frame, "TAGS", (x, y - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, GOLD, 1)
        t = time.time()
        for i in range(self.max_tags):
            cy = y + i * 28 + 14
            cx = x + 15
            if i < self.tags:
                # Bloom animation for recent tags
                bloom = False
                if i < len(self.bloom_t):
                    age = t - self.bloom_t[i]
                    if age < 0.6:
                        bloom = True
                        scale = int(10 + 6 * math.sin(age * math.pi / 0.6))
                        cv2.circle(frame, (cx, cy), scale, GREEN, -1)
                        cv2.circle(frame, (cx, cy), scale + 3, GREEN, 1)
                if not bloom:
                    cv2.circle(frame, (cx, cy), 10, GREEN, -1)
                cv2.circle(frame, (cx, cy), 12, GOLD, 1)
            else:
                cv2.circle(frame, (cx, cy), 10, DIM, 1)
        # Progress fraction text
        cv2.putText(frame, f"{self.tags}/{self.max_tags}",
                    (x - 2, y + self.max_tags * 28 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, GOLD, 1)
        return frame


class OptimisticHUD:
    """
    Main HUD compositor.
    Call draw() every frame with current system state.
    """
    def __init__(self, frame_w: int, frame_h: int):
        self.fw = frame_w
        self.fh = frame_h

        self.ping       = PingEffect()
        self.spinner    = SpinningReacquire()
        self.golden     = GoldenPath()
        self.progress   = ProgressBar(max_tags=10)

        self._prev_locked_id = None
        self._suggestion     = None   # (text, bbox) for "Did you mean?"
        self._msg            = ""
        self._msg_t          = 0.0

    # ── Sensor panel (gyro + lidar) ───────────────────────────────────────────
    def _draw_sensors(self, frame: np.ndarray, sd: Dict, x: int, y: int):
        """Right-side panel: gyro attitude + lidar distance + horizon."""
        panel_w, panel_h = 310, 215   # wider to fit horizon on the right
        draw_rounded_rect(frame, (x - 4, y - 4),
                          (x + panel_w, y + panel_h), BG, radius=8, alpha=0.75)

        roll  = sd.get("roll",  0.0)
        pitch = sd.get("pitch", 0.0)
        yaw   = sd.get("yaw",   0.0)
        rr    = sd.get("roll_rate",  0.0)
        pr    = sd.get("pitch_rate", 0.0)
        yr    = sd.get("yaw_rate",   0.0)
        tilt  = sd.get("tilt_angle", 0.0)
        lidar = sd.get("lidar_dist", -1.0)
        lidar_ok = sd.get("lidar_ok", False)
        gyro_ok  = sd.get("gyro_ok",  False)

        # ── Header ────────────────────────────────────────────────────────────
        cv2.putText(frame, "SENSORS", (x, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, CYAN, 1)

        # ── Text column (left side of panel) ──────────────────────────────────
        gyro_col = GREEN if gyro_ok else (80, 80, 80)
        rows = [
            (f"ROLL   {roll:+6.1f} deg",  gyro_col),
            (f"PITCH  {pitch:+6.1f} deg", gyro_col),
            (f"YAW    {yaw:+6.1f} deg",   gyro_col),
            (f"R.rate {rr:+5.1f} d/s",    DIM),
            (f"P.rate {pr:+5.1f} d/s",    DIM),
            (f"Y.rate {yr:+5.1f} d/s",    DIM),
            (f"TILT   {tilt:5.1f} deg",   GOLD if tilt > 15 else gyro_col),
        ]
        for i, (txt, col) in enumerate(rows):
            cv2.putText(frame, txt, (x, y + 34 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

        # LiDAR row
        if lidar_ok and lidar >= 0:
            lidar_col = (0, 0, 220) if lidar < 0.5 else GREEN if lidar < 5.0 else GOLD
            lidar_txt = f"LIDAR  {lidar:.2f} m"
        else:
            lidar_col = DIM
            lidar_txt = "LIDAR  -- no sensor"
        cv2.putText(frame, lidar_txt, (x, y + 34 + len(rows) * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, lidar_col, 1)

        # ── Artificial horizon (right side of panel, clear of text) ───────────
        horizon_cx = x + 255   # right of text column (text ends ~x+190)
        horizon_cy = y + 110   # vertically centered in panel
        self._draw_horizon(frame, horizon_cx, horizon_cy, 42, roll, pitch)

    def _draw_horizon(self, frame: np.ndarray, cx: int, cy: int,
                      r: int, roll: float, pitch: float):
        """Mini artificial horizon indicator."""
        # Background circle
        cv2.circle(frame, (cx, cy), r, DIM, 1)

        # Horizon line rotated by roll
        angle_rad = math.radians(roll)
        pitch_px  = int(pitch * r / 30.0)   # 30 deg = full radius

        dx = int(r * math.cos(angle_rad))
        dy = int(r * math.sin(angle_rad))

        # Sky / ground split
        pts_sky = np.array([
            [cx - dx, cy - dy - pitch_px],
            [cx + dx, cy + dy - pitch_px],
            [cx + r,  cy - r],
            [cx - r,  cy - r],
        ], dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts_sky], (100, 60, 20))   # dark blue sky
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        # Horizon line
        cv2.line(frame,
                 (cx - dx, cy - dy - pitch_px),
                 (cx + dx, cy + dy - pitch_px),
                 WHITE, 1)

        # Center cross
        cv2.line(frame, (cx - 8, cy), (cx - 3, cy), GOLD, 2)
        cv2.line(frame, (cx + 3, cy), (cx + 8, cy), GOLD, 2)
        cv2.circle(frame, (cx, cy), 2, GOLD, -1)

        # Clip to circle
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)

    # ── Telemetry panel ───────────────────────────────────────────────────────
    def _draw_telemetry(self, frame: np.ndarray, telem: Dict, x: int, y: int):
        """Left-side telemetry panel fed from Mission Planner / MAVLink."""
        panel_w, panel_h = 210, 200
        draw_rounded_rect(frame, (x - 4, y - 4),
                          (x + panel_w, y + panel_h), BG, radius=8, alpha=0.75)

        armed   = telem.get("armed", False)
        mode    = telem.get("mode", "---")
        alt     = telem.get("alt_rel", 0.0)
        spd     = telem.get("groundspeed", 0.0)
        bat_pct = telem.get("battery_pct", -1)
        bat_v   = telem.get("battery_v", 0.0)
        gps_fix = telem.get("gps_fix", 0)
        sats    = telem.get("satellites", 0)
        roll    = telem.get("roll", 0.0)
        pitch   = telem.get("pitch", 0.0)
        hdg     = telem.get("heading", 0)

        arm_col  = GREEN if armed  else (0, 0, 220)
        arm_txt  = "ARMED" if armed else "DISARMED"
        gps_col  = GREEN if gps_fix >= 3 else GOLD if gps_fix == 2 else (0, 0, 220)
        gps_txt  = ["NO FIX", "NO FIX", "2D FIX", "3D FIX",
                    "DGPS", "RTK FLOAT", "RTK FIXED"].get(gps_fix,
                    ["NO FIX","NO FIX","2D","3D","DGPS","RTK~","RTK"][min(gps_fix,6)])

        bat_col  = GREEN if bat_pct > 50 else GOLD if bat_pct > 20 else (0, 0, 220)

        rows = [
            (arm_txt,              arm_col),
            (f"MODE  {mode}",      CYAN),
            (f"ALT   {alt:.1f} m", WHITE),
            (f"SPD   {spd:.1f} m/s", WHITE),
            (f"HDG   {hdg}°",      WHITE),
            (f"R/P   {roll:.1f}° / {pitch:.1f}°", DIM),
            (f"GPS   {gps_txt} ({sats} sats)", gps_col),
            (f"BAT   {bat_v:.1f}V  {bat_pct}%", bat_col),
        ]
        for i, (txt, col) in enumerate(rows):
            cv2.putText(frame, txt, (x, y + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

        # Battery bar
        if bat_pct >= 0:
            bx, by = x, y + len(rows) * 24 + 4
            bar_full = panel_w - 8
            bar_fill = int(bar_full * bat_pct / 100)
            cv2.rectangle(frame, (bx, by), (bx + bar_full, by + 8), DIM, 1)
            cv2.rectangle(frame, (bx, by), (bx + bar_fill, by + 8), bat_col, -1)

    # ── Public triggers ───────────────────────────────────────────────────────
    def on_lock(self, center: Tuple[int, int]):
        self.ping.trigger(center)
        self.spinner.hide()
        self.progress.add_tag()
        self._msg   = "Clear View."
        self._msg_t = time.time()

    def on_lost(self, center: Tuple[int, int]):
        self.spinner.show(center)
        self._msg   = "Out of view. Reacquiring..."
        self._msg_t = time.time()

    def on_reacquired(self):
        self.spinner.hide()

    def suggest(self, text: str, bbox: Tuple):
        self._suggestion = (text, bbox)

    def clear_suggestion(self):
        self._suggestion = None

    # ── Main draw ─────────────────────────────────────────────────────────────
    def draw(self, frame: np.ndarray,
             tracks: List[Dict],
             locked_track: Optional[Dict],
             follow_enabled: bool,
             velocities: Tuple[float, float, float],
             cam_fps: float,
             display_fps: float,
             test_mode: bool,
             remote_ip: str = "",
             telemetry: Optional[Dict] = None,
             sensor_data: Optional[Dict] = None) -> np.ndarray:

        h, w = frame.shape[:2]
        t    = time.time()

        # ── Top bar ───────────────────────────────────────────────────────────
        draw_rounded_rect(frame, (0, 0), (w, 44), BG, radius=0, alpha=0.75)
        cv2.putText(frame, "DRONE AI  //  CO-PILOT ACTIVE",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, CYAN, 1)
        mode_col = GREEN if follow_enabled else GOLD
        mode_txt = "FOLLOW: ON" if follow_enabled else "FOLLOW: OFF"
        cv2.putText(frame, mode_txt, (w // 2 - 70, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_col, 2)
        cv2.putText(frame, f"FPS {display_fps:.0f}  CAM {cam_fps:.0f}",
                    (w - 180, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GOLD, 1)

        # ── Mission Planner telemetry panel (left side) ───────────────────────
        if telemetry:
            self._draw_telemetry(frame, telemetry, 12, 55)

        # ── Gyro + LiDAR sensor panel (right side, below progress bar) ────────
        if sensor_data:
            self._draw_sensors(frame, sensor_data, w - 325, 60)

        # ── Crosshair ─────────────────────────────────────────────────────────
        cx, cy = w // 2, h // 2
        pulse = int(6 + 3 * math.sin(t * 3))
        cv2.circle(frame, (cx, cy), pulse, CYAN, 1)
        cv2.line(frame, (cx - 20, cy), (cx - 8, cy), CYAN, 1)
        cv2.line(frame, (cx + 8,  cy), (cx + 20, cy), CYAN, 1)
        cv2.line(frame, (cx, cy - 20), (cx, cy - 8), CYAN, 1)
        cv2.line(frame, (cx, cy + 8),  (cx, cy + 20), CYAN, 1)

        # ── All tracks (soft cyan boxes) ──────────────────────────────────────
        for tr in tracks:
            if locked_track and tr['track_id'] == locked_track['track_id']:
                continue
            x1, y1, x2, y2 = tr['bbox']
            cls_name = tr.get('class_name') or _CLASS_NAMES.get(tr.get('class'), "")
            # Show identity label if available, otherwise class name
            face_label = tr.get('face_label')
            display_label = face_label if face_label else f"{cls_name} ID:{tr['track_id']}"
            label_color = GREEN if (face_label and tr.get('identity', 'Unknown') != 'Unknown') else DIM
            cv2.rectangle(frame, (x1, y1), (x2, y2), label_color, 1)
            cv2.putText(frame, display_label,
                        (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1)

        # ── Locked target ─────────────────────────────────────────────────────
        if locked_track:
            x1, y1, x2, y2 = locked_track['bbox']
            tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2

            # Pulsing gold border
            pulse2 = int(2 + 1.5 * math.sin(t * 5))
            cv2.rectangle(frame, (x1 - pulse2, y1 - pulse2),
                          (x2 + pulse2, y2 + pulse2), GOLD, 2)

            # Corner brackets
            sz = 18
            for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                cv2.line(frame, (px, py), (px + dx*sz, py), GREEN, 3)
                cv2.line(frame, (px, py), (px, py + dy*sz), GREEN, 3)

            # Center dot + arrow from frame center
            cv2.circle(frame, (tcx, tcy), 5, GREEN, -1)
            cv2.arrowedLine(frame, (cx, cy), (tcx, tcy), CYAN, 1, tipLength=0.15)

            # Label chip — show identity if available
            cls_id   = locked_track.get('class')
            cls_name = locked_track.get('class_name') or _CLASS_NAMES.get(cls_id, "") if cls_id is not None else ""
            face_label = locked_track.get('face_label')
            if face_label:
                label = f"LOCKED  {face_label}"
            else:
                label = f"LOCKED  {cls_name}  ID:{locked_track['track_id']}"
            lw, lh = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            draw_rounded_rect(frame, (x1, y1 - lh - 18), (x1 + lw + 12, y1 - 4),
                              BG, radius=6, alpha=0.8)
            cv2.putText(frame, label, (x1 + 6, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

            # Ping burst
            frame = self.ping.draw(frame)

            # Golden path on mini-map (bottom-right corner)
            mm_x, mm_y, mm_w, mm_h = w - 160, h - 130, 150, 120
            draw_rounded_rect(frame, (mm_x, mm_y), (mm_x + mm_w, mm_y + mm_h),
                              BG, radius=8, alpha=0.7)
            cv2.putText(frame, "MINI-MAP", (mm_x + 8, mm_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, GOLD, 1)
            # Scale positions to mini-map
            scale_x = mm_w / w
            scale_y = mm_h / h
            d_mm = (mm_x + int(cx * scale_x), mm_y + int(cy * scale_y))
            t_mm = (mm_x + int(tcx * scale_x), mm_y + int(tcy * scale_y))
            cv2.circle(frame, d_mm, 4, CYAN, -1)   # drone
            cv2.circle(frame, t_mm, 4, GREEN, -1)  # target
            frame = self.golden.draw(frame, d_mm, t_mm,
                                     (mm_x, mm_y, mm_w, mm_h))

        else:
            # No lock — spinner if reacquiring
            frame = self.spinner.draw(frame)

        # ── Velocity HUD (bottom bar) ─────────────────────────────────────────
        yaw, fwd, vert = velocities
        bar_y = h - 48
        draw_rounded_rect(frame, (0, bar_y - 8), (w, h), BG, radius=0, alpha=0.7)

        def vel_bar(label, val, bx, col):
            cv2.putText(frame, label, (bx, bar_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
            bar_len = int(abs(val) * 60)
            bar_col = col if val >= 0 else GOLD
            cv2.rectangle(frame, (bx + 40, bar_y + 2),
                          (bx + 40 + bar_len, bar_y + 14), bar_col, -1)
            cv2.putText(frame, f"{val:+.2f}", (bx + 110, bar_y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)

        vel_bar("YAW",  yaw,  10,  CYAN)
        vel_bar("FWD",  fwd,  170, GREEN)
        vel_bar("VERT", vert, 330, GOLD)

        # Keys hint
        cv2.putText(frame, "CLICK=lock  R=unlock  F=follow  V=record  P=profile  O=online-learn  I=face-recog  Q=quit",
                    (w // 2 - 310, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, DIM, 1)

        # ── "Did you mean?" suggestion ────────────────────────────────────────
        if self._suggestion:
            text, bbox = self._suggestion
            sx1, sy1, sx2, sy2 = bbox
            scx, scy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
            # Dotted box
            for i in range(0, (sx2 - sx1), 8):
                if i % 16 < 8:
                    cv2.line(frame, (sx1 + i, sy1), (sx1 + i + 8, sy1), GOLD, 1)
                    cv2.line(frame, (sx1 + i, sy2), (sx1 + i + 8, sy2), GOLD, 1)
            for i in range(0, (sy2 - sy1), 8):
                if i % 16 < 8:
                    cv2.line(frame, (sx1, sy1 + i), (sx1, sy1 + i + 8), GOLD, 1)
                    cv2.line(frame, (sx2, sy1 + i), (sx2, sy1 + i + 8), GOLD, 1)
            cv2.putText(frame, text, (sx1, sy1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, GOLD, 1)

        # ── Floating message ──────────────────────────────────────────────────
        if self._msg and time.time() - self._msg_t < 2.5:
            fade = max(0.0, 1.0 - (time.time() - self._msg_t) / 2.5)
            col  = tuple(int(c * fade) for c in GREEN)
            cv2.putText(frame, self._msg, (cx - 120, cy - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

        # ── Progress bar (right side) ─────────────────────────────────────────
        frame = self.progress.draw(frame, w - 55, 60)

        # ── Remote IP ─────────────────────────────────────────────────────────
        if remote_ip:
            cv2.putText(frame, f"Remote: {remote_ip}:9000",
                        (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GOLD, 1)

        # ── TEST MODE badge ───────────────────────────────────────────────────
        if test_mode:
            draw_rounded_rect(frame, (12, h - 90), (130, h - 68), BG, radius=6, alpha=0.8)
            cv2.putText(frame, "TEST MODE", (18, h - 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, CYAN, 1)

        return frame
