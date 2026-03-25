"""
Optical flow tracker for anti-drone mode.
Uses Lucas-Kanade sparse optical flow to keep lock on a target
even when YOLO misses frames — critical for fast-moving aerial objects.

Flow:
  1. On lock: extract Shi-Tomasi corners inside target bbox
  2. Each frame: track those points with LK optical flow
  3. Derive new bbox from point cluster centroid + scale
  4. If YOLO re-detects the target, re-seed the points (refresh)
  5. If point count drops below threshold → lock lost
"""
import cv2
import numpy as np
from typing import Optional, Tuple, Dict
import time


# Lucas-Kanade params
_LK_PARAMS = dict(
    winSize   = (21, 21),
    maxLevel  = 3,
    criteria  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

# Shi-Tomasi corner detection params
_CORNER_PARAMS = dict(
    maxCorners   = 80,
    qualityLevel = 0.2,
    minDistance  = 5,
    blockSize    = 7,
)

MIN_POINTS      = 4     # below this → lock lost
RESEED_INTERVAL = 1.5   # seconds between point refreshes from YOLO bbox


class OpticalTracker:
    """
    Sparse LK optical flow tracker.
    Wraps a single target — instantiate one per locked target.
    """
    def __init__(self):
        self.active      = False
        self.prev_gray   = None
        self.points      = None          # (N,1,2) float32
        self.bbox        = None          # (x1,y1,x2,y2)
        self._last_reseed = 0.0
        self._init_bbox  = None          # bbox at seed time (for scale ref)

    # ── Seed / re-seed ────────────────────────────────────────────────────────
    def seed(self, frame: np.ndarray, bbox: Tuple[int,int,int,int]):
        """Initialise tracker from a YOLO/DeepSORT bbox."""
        x1, y1, x2, y2 = bbox
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Extract ROI with small padding
        pad = 4
        rx1, ry1 = max(0, x1-pad), max(0, y1-pad)
        rx2, ry2 = min(gray.shape[1]-1, x2+pad), min(gray.shape[0]-1, y2+pad)
        roi = gray[ry1:ry2, rx1:rx2]

        if roi.size == 0:
            return

        pts = cv2.goodFeaturesToTrack(roi, **_CORNER_PARAMS)
        if pts is None or len(pts) < MIN_POINTS:
            # Fall back to grid of points inside bbox
            pts = self._grid_points(x1, y1, x2, y2)

        # Shift points back to full-frame coords
        pts[:, 0, 0] += rx1
        pts[:, 0, 1] += ry1

        self.points      = pts.astype(np.float32)
        self.prev_gray   = gray
        self.bbox        = bbox
        self._init_bbox  = bbox
        self._last_reseed = time.time()
        self.active      = True

    def _grid_points(self, x1, y1, x2, y2, n=5) -> np.ndarray:
        """Fallback: uniform grid of points inside bbox."""
        xs = np.linspace(x1 + 4, x2 - 4, n)
        ys = np.linspace(y1 + 4, y2 - 4, n)
        pts = np.array([[[x, y]] for y in ys for x in xs], dtype=np.float32)
        return pts

    # ── Update ────────────────────────────────────────────────────────────────
    def update(self, frame: np.ndarray,
               yolo_bbox: Optional[Tuple] = None) -> Optional[Tuple[int,int,int,int]]:
        """
        Track one frame. Optionally re-seed from fresh YOLO detection.
        Returns updated bbox or None if lost.
        """
        if not self.active or self.points is None or self.prev_gray is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Re-seed from YOLO if available and interval elapsed
        if yolo_bbox is not None and (time.time() - self._last_reseed) > RESEED_INTERVAL:
            self.seed(frame, yolo_bbox)
            return yolo_bbox

        # LK optical flow
        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.points, None, **_LK_PARAMS
        )

        if new_pts is None or status is None:
            self.active = False
            return None

        # Keep only good points
        good_new = new_pts[status.flatten() == 1]
        good_old = self.points[status.flatten() == 1]

        if len(good_new) < MIN_POINTS:
            self.active = False
            return None

        # Derive bbox from point cluster
        xs = good_new[:, 0]
        ys = good_new[:, 1]

        # Estimate scale change from point spread
        if self._init_bbox:
            ix1, iy1, ix2, iy2 = self._init_bbox
            init_w = max(1, ix2 - ix1)
            init_h = max(1, iy2 - iy1)
        else:
            init_w = init_h = 60

        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        hw = init_w / 2
        hh = init_h / 2

        x1 = int(cx - hw)
        y1 = int(cy - hh)
        x2 = int(cx + hw)
        y2 = int(cy + hh)

        # Clamp to frame
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw-1, x2), min(fh-1, y2)

        self.points    = good_new.reshape(-1, 1, 2)
        self.prev_gray = gray
        self.bbox      = (x1, y1, x2, y2)
        return self.bbox

    def stop(self):
        self.active = False
        self.points = None

    def get_flow_vectors(self) -> Optional[np.ndarray]:
        """Return current tracked points for visualisation."""
        return self.points


class ThreatAssessor:
    """
    Estimates threat level and intercept vector for a locked target.
    Tracks velocity history to compute heading and closing speed.
    """
    def __init__(self, history_len: int = 12):
        self._history   = []   # list of (time, cx, cy)
        self._history_len = history_len

    def update(self, bbox: Tuple[int,int,int,int]):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self._history.append((time.time(), cx, cy))
        if len(self._history) > self._history_len:
            self._history.pop(0)

    def velocity(self) -> Tuple[float, float]:
        """Returns (vx, vy) pixels/sec over last N frames."""
        if len(self._history) < 2:
            return 0.0, 0.0
        t0, x0, y0 = self._history[0]
        t1, x1, y1 = self._history[-1]
        dt = max(t1 - t0, 0.001)
        return (x1 - x0) / dt, (y1 - y0) / dt

    def speed(self) -> float:
        vx, vy = self.velocity()
        return float(np.hypot(vx, vy))

    def heading_deg(self) -> float:
        vx, vy = self.velocity()
        return float(np.degrees(np.arctan2(vy, vx)))

    def threat_level(self, frame_w: int, frame_h: int,
                     bbox: Tuple[int,int,int,int]) -> str:
        """
        HIGH  — fast + large + closing toward center
        MED   — moderate speed or size
        LOW   — slow / small / moving away
        """
        spd = self.speed()
        area = (bbox[2]-bbox[0]) * (bbox[3]-bbox[1])
        frame_area = frame_w * frame_h
        size_frac = area / max(frame_area, 1)

        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        dist_to_center = np.hypot(cx - frame_w/2, cy - frame_h/2)
        closing = dist_to_center < (frame_w * 0.25)

        if spd > 80 and size_frac > 0.02 and closing:
            return "HIGH"
        elif spd > 30 or size_frac > 0.01:
            return "MED"
        return "LOW"

    def predicted_pos(self, frames_ahead: int = 5,
                      fps: float = 30.0) -> Optional[Tuple[float, float]]:
        """Simple linear prediction of target position."""
        if len(self._history) < 2:
            return None
        _, cx, cy = self._history[-1]
        vx, vy = self.velocity()
        dt = frames_ahead / fps
        return cx + vx * dt, cy + vy * dt

    def reset(self):
        self._history.clear()
