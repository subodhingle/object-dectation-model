"""
Optimized video stream — DSHOW + MJPG, zero-copy latest-frame buffer.
Capture thread reads as fast as the camera allows and always holds the
newest frame. Main thread grabs it instantly with no blocking.
"""
import cv2
import threading
import time
import numpy as np
from typing import Optional, Tuple


CAMERA_PROFILES = {
    0: (1280, 720, 30),
    1: (1280, 720, 30),
}
DEFAULT_PROFILE = (1280, 720, 30)


class VideoStream:
    def __init__(self, source=0, width: int = None, height: int = None, fps: int = None):
        self.source = source

        # Auto-select profile if not overridden
        if isinstance(source, int) and source in CAMERA_PROFILES:
            pw, ph, pf = CAMERA_PROFILES[source]
        else:
            pw, ph, pf = DEFAULT_PROFILE

        self.width  = width  if width  is not None else pw
        self.height = height if height is not None else ph
        self.fps    = fps    if fps    is not None else pf

        self._cap     = None
        self._frame   = None
        self._stopped = False
        self._lock    = threading.Lock()

        # Stats
        self._cap_fps    = 0.0
        self._frame_cnt  = 0
        self._t0         = time.time()
        self.quality_ok  = False

    # ── Start ─────────────────────────────────────────────────────────────────
    def start(self) -> "VideoStream":
        self._open_cap()
        threading.Thread(target=self._capture_loop, daemon=True, name="CamCapture").start()
        deadline = time.time() + 4.0
        while self._frame is None and time.time() < deadline:
            time.sleep(0.02)
        if self._frame is None:
            raise RuntimeError(f"[VideoStream] No frame from source: {self.source}")
        self._check_quality()
        print(f"[VideoStream] Ready — {self.width}x{self.height} @ {self.fps}fps  "
              f"source={self.source}  quality={'OK' if self.quality_ok else 'WARN'}")
        return self

    # ── Open capture ──────────────────────────────────────────────────────────
    def _open_cap(self):
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            raise RuntimeError(f"[VideoStream] Cannot open: {self.source}")

        # Try MJPG first (lower USB bandwidth = less latency)
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS,          self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        # Verify a frame actually comes through; if not, retry without MJPG
        ok = False
        for _ in range(5):
            ret, f = cap.read()
            if ret and f is not None:
                ok = True
                break

        if not ok:
            print("[VideoStream] MJPG failed — retrying with default codec")
            cap.release()
            if isinstance(self.source, int):
                cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS,          self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        # Drain stale frames from driver buffer
        for _ in range(4):
            cap.read()

        aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        af = cap.get(cv2.CAP_PROP_FPS)
        print(f"[VideoStream] Camera {self.source} → {aw}x{ah} @ {af:.0f}fps")

        self._cap = cap

    # ── Quality check ─────────────────────────────────────────────────────────
    def _check_quality(self):
        frames = []
        t_start = time.time()
        for _ in range(10):
            with self._lock:
                f = self._frame
            if f is not None:
                frames.append(f)
            time.sleep(0.04)
        elapsed = time.time() - t_start

        if not frames:
            print("[VideoStream] Quality check: no frames")
            return

        sample = frames[-1]
        gray   = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)

        sharpness  = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = float(np.mean(gray))
        actual_fps = len(frames) / elapsed

        sharp_ok  = sharpness  > 40.0
        bright_ok = 20.0 < brightness < 240.0
        fps_ok    = actual_fps > (self.fps * 0.5)

        self.quality_ok = sharp_ok and bright_ok and fps_ok

        print(f"[VideoStream] Quality — sharpness:{sharpness:.1f} "
              f"brightness:{brightness:.1f} fps:{actual_fps:.1f}  "
              f"{'✓ PASS' if self.quality_ok else '✗ WARN'}")

        if not sharp_ok:
            print("[VideoStream]   ↳ Low sharpness — check focus or lighting")
        if not bright_ok:
            print("[VideoStream]   ↳ Brightness out of range — check exposure")
        if not fps_ok:
            print(f"[VideoStream]   ↳ FPS low ({actual_fps:.1f} < {self.fps*0.5:.0f}) — USB bandwidth issue?")

    # ── Image enhancement ─────────────────────────────────────────────────────
    def _enhance(self, frame: np.ndarray) -> np.ndarray:
        """Unsharp mask sharpen + mild contrast/brightness boost."""
        blur  = cv2.GaussianBlur(frame, (0, 0), sigmaX=2)
        frame = cv2.addWeighted(frame, 1.5, blur, -0.5, 0)
        frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=5)
        return frame

    # ── Capture loop ──────────────────────────────────────────────────────────
    def _capture_loop(self):
        frame_interval = 1.0 / self.fps
        next_time = time.time()

        while not self._stopped:
            ret, frame = self._cap.read()

            if not ret or frame is None:
                print("[VideoStream] Read failed — reconnecting...")
                self._reconnect()
                continue

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height),
                                   interpolation=cv2.INTER_LINEAR)

            frame = self._enhance(frame)

            with self._lock:
                self._frame = frame
            self._frame_cnt += 1
            elapsed = time.time() - self._t0
            if elapsed >= 2.0:
                self._cap_fps   = self._frame_cnt / elapsed
                self._frame_cnt = 0
                self._t0        = time.time()

            # Pace to target FPS
            next_time += frame_interval
            sleep_t = next_time - time.time()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_time = time.time()

    # ── Read ──────────────────────────────────────────────────────────────────
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame

    def get_capture_fps(self) -> float:
        return round(self._cap_fps, 1)

    # ── Reconnect ─────────────────────────────────────────────────────────────
    def _reconnect(self):
        if self._cap:
            self._cap.release()
        time.sleep(1.0)
        try:
            self._open_cap()
            print("[VideoStream] Reconnected")
        except RuntimeError as e:
            print(f"[VideoStream] Reconnect failed: {e}")

    # ── Stop ──────────────────────────────────────────────────────────────────
    def stop(self):
        self._stopped = True
        time.sleep(0.1)
        if self._cap:
            self._cap.release()
        print("[VideoStream] Stopped")

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass
