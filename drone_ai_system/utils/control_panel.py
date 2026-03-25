"""
Control Panel - Target locking UI with manual/auto mode
Renders as a side panel next to the camera feed
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple


# Panel dimensions
PANEL_W = 280
PANEL_H = 480
BG_COLOR      = (20, 20, 20)
HEADER_COLOR  = (40, 40, 40)
ACCENT        = (0, 200, 100)
ACCENT_RED    = (0, 60, 220)
ACCENT_YELLOW = (0, 200, 220)
TEXT_COLOR    = (220, 220, 220)
DIM_COLOR     = (100, 100, 100)
LOCKED_COLOR  = (0, 255, 80)
MANUAL_COLOR  = (0, 180, 255)


class ControlPanel:
    def __init__(self):
        self.mode          = "AUTO"   # "AUTO" or "MANUAL"
        self.locked_id     = None     # currently locked track ID
        self.click_pos     = None     # last mouse click on video frame
        self._btn_auto     = (10, 60, 125, 95)    # x1,y1,x2,y2
        self._btn_manual   = (140, 60, 270, 95)
        self._btn_unlock   = (10, 105, 270, 135)

    # ── Mode helpers ─────────────────────────────────────────────────────────
    def set_auto(self):
        self.mode      = "AUTO"
        self.locked_id = None
        self.click_pos = None

    def set_manual(self):
        self.mode = "MANUAL"

    def lock_track(self, track_id: int):
        self.locked_id = track_id

    def unlock(self):
        self.locked_id = None
        self.click_pos = None

    # ── Pick target from click position ──────────────────────────────────────
    def pick_target_from_click(self, tracks: List[Dict]) -> Optional[int]:
        """Return track_id of the track whose bbox contains click_pos"""
        if self.click_pos is None or not tracks:
            return None
        cx, cy = self.click_pos
        for t in tracks:
            x1, y1, x2, y2 = t['bbox']
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                self.click_pos = None
                return t['track_id']
        self.click_pos = None
        return None

    # ── Auto pick closest to center ──────────────────────────────────────────
    def auto_pick(self, tracks: List[Dict], frame_w: int, frame_h: int) -> Optional[int]:
        if not tracks:
            return None
        cx, cy = frame_w // 2, frame_h // 2
        best, best_d = None, float('inf')
        for t in tracks:
            x1, y1, x2, y2 = t['bbox']
            tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
            d = (tx - cx)**2 + (ty - cy)**2
            if d < best_d:
                best_d = d
                best = t['track_id']
        return best

    # ── Draw panel ───────────────────────────────────────────────────────────
    def draw(self, tracks: List[Dict], velocities: Optional[Tuple],
             fps: float, mavlink: bool) -> np.ndarray:
        panel = np.full((PANEL_H, PANEL_W, 3), BG_COLOR, dtype=np.uint8)

        # ── Header ───────────────────────────────────────────────────────────
        cv2.rectangle(panel, (0, 0), (PANEL_W, 45), HEADER_COLOR, -1)
        cv2.putText(panel, "DRONE AI  CONTROL", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ACCENT, 2)

        # ── Mode buttons ─────────────────────────────────────────────────────
        auto_col   = ACCENT       if self.mode == "AUTO"   else DIM_COLOR
        manual_col = MANUAL_COLOR if self.mode == "MANUAL" else DIM_COLOR
        cv2.rectangle(panel, (10, 60), (125, 95), auto_col, -1)
        cv2.rectangle(panel, (140, 60), (270, 95), manual_col, -1)
        cv2.putText(panel, "AUTO",   (35, 84),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.putText(panel, "MANUAL", (155, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

        # ── Unlock button ────────────────────────────────────────────────────
        cv2.rectangle(panel, (10, 105), (270, 135), ACCENT_RED, -1)
        cv2.putText(panel, "UNLOCK TARGET", (60, 127),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # ── Lock status ──────────────────────────────────────────────────────
        cv2.line(panel, (10, 148), (270, 148), (50, 50, 50), 1)
        status_col = LOCKED_COLOR if self.locked_id is not None else ACCENT_YELLOW
        status_txt = f"LOCKED  ID:{self.locked_id}" if self.locked_id is not None else "NO TARGET"
        cv2.putText(panel, "TARGET STATUS", (10, 168),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM_COLOR, 1)
        cv2.putText(panel, status_txt, (10, 192),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2)

        # ── Track list ───────────────────────────────────────────────────────
        cv2.line(panel, (10, 208), (270, 208), (50, 50, 50), 1)
        cv2.putText(panel, f"TRACKS  ({len(tracks)})", (10, 228),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM_COLOR, 1)
        y = 248
        for t in tracks[:6]:
            tid = t['track_id']
            x1, y1, x2, y2 = t['bbox']
            w, h = x2 - x1, y2 - y1
            col = LOCKED_COLOR if tid == self.locked_id else TEXT_COLOR
            cv2.putText(panel, f"  ID {tid:>3}  {w}x{h}px", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            y += 20
        if len(tracks) > 6:
            cv2.putText(panel, f"  ...+{len(tracks)-6} more", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, DIM_COLOR, 1)

        # ── Velocities ───────────────────────────────────────────────────────
        cv2.line(panel, (10, 380), (270, 380), (50, 50, 50), 1)
        cv2.putText(panel, "PID VELOCITIES", (10, 398),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM_COLOR, 1)
        if velocities:
            yaw, fwd, vert = velocities
            cv2.putText(panel, f"  Yaw:     {yaw:+.3f}", (10, 418),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
            cv2.putText(panel, f"  Forward: {fwd:+.3f}", (10, 436),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
            cv2.putText(panel, f"  Vertical:{vert:+.3f}", (10, 454),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
        else:
            cv2.putText(panel, "  ---", (10, 420),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM_COLOR, 1)

        # ── Footer ───────────────────────────────────────────────────────────
        mav_col = ACCENT if mavlink else ACCENT_RED
        mav_txt = "MAVLink: ON" if mavlink else "MAVLink: OFF"
        cv2.putText(panel, f"FPS:{fps:4.1f}  {mav_txt}", (10, PANEL_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, mav_col, 1)

        return panel

    # ── Handle panel mouse clicks ─────────────────────────────────────────────
    def handle_panel_click(self, px: int, py: int):
        """px, py are coordinates within the panel image"""
        x1, y1, x2, y2 = self._btn_auto
        if x1 <= px <= x2 and y1 <= py <= y2:
            self.set_auto()
            return
        x1, y1, x2, y2 = self._btn_manual
        if x1 <= px <= x2 and y1 <= py <= y2:
            self.set_manual()
            return
        x1, y1, x2, y2 = self._btn_unlock
        if x1 <= px <= x2 and y1 <= py <= y2:
            self.unlock()
            return
