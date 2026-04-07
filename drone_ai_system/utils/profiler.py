"""
Performance profiler — measures per-component timing and displays on HUD.

Tracks:
  - Detection (YOLO/NanoDet inference)
  - Tracking  (DeepSORT update)
  - Follow    (PID compute)
  - Display   (HUD draw + imshow)
  - Total loop FPS

Usage:
    prof = Profiler()
    with prof.measure("detection"):
        detections = detector.detect(frame)
    overlay = prof.draw(frame)
"""
import time
import cv2
import numpy as np
from collections import deque
from contextlib import contextmanager
from typing import Dict


_HISTORY = 60   # frames of history for rolling average


class Profiler:
    def __init__(self):
        self._timings: Dict[str, deque] = {}
        self._start:   Dict[str, float] = {}
        self.enabled = True

    @contextmanager
    def measure(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if name not in self._timings:
                self._timings[name] = deque(maxlen=_HISTORY)
            self._timings[name].append(elapsed_ms)

    def avg(self, name: str) -> float:
        if name not in self._timings or not self._timings[name]:
            return 0.0
        return sum(self._timings[name]) / len(self._timings[name])

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw timing overlay in bottom-left corner."""
        if not self.enabled or not self._timings:
            return frame

        h, w = frame.shape[:2]
        names  = list(self._timings.keys())
        n_rows = len(names) + 1
        panel_h = n_rows * 18 + 12
        panel_w = 200

        # Semi-transparent background
        x0, y0 = 8, h - panel_h - 55
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h),
                      (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, "TIMING (ms)", (x0 + 4, y0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

        total = 0.0
        for i, name in enumerate(names):
            avg_ms = self.avg(name)
            total += avg_ms
            # Color: green < 10ms, yellow < 30ms, red >= 30ms
            col = (80, 220, 80) if avg_ms < 10 else \
                  (0, 200, 255) if avg_ms < 30 else (0, 80, 220)
            bar_w = int(min(avg_ms * 2, 80))
            y = y0 + 26 + i * 18
            cv2.putText(frame, f"{name:<12}{avg_ms:5.1f}", (x0 + 4, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
            cv2.rectangle(frame, (x0 + 130, y - 9),
                          (x0 + 130 + bar_w, y - 2), col, -1)

        # Total
        y = y0 + 26 + len(names) * 18
        cv2.putText(frame, f"{'total':<12}{total:5.1f}", (x0 + 4, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

        return frame
