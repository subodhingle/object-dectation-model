"""
Session Recorder — saves annotated video + detection log.

Records:
  - Annotated video (MP4, H264) with HUD overlay
  - JSON log: per-frame detections, track IDs, velocities, sensor data
  - Auto-named by timestamp: recordings/session_YYYYMMDD_HHMMSS.mp4

Usage:
    rec = Recorder(frame_w=1280, frame_h=720, fps=30)
    rec.start()
    rec.write(frame, tracks, locked_track, velocities, sensor_data)
    rec.stop()   # flushes and closes file
"""
import cv2
import json
import os
import threading
import queue
import time
from datetime import datetime
from typing import Optional, List, Dict, Tuple


RECORDINGS_DIR = "recordings"


class Recorder:
    def __init__(self, frame_w: int = 1280, frame_h: int = 720, fps: float = 30.0):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.fps     = fps

        self._writer  = None
        self._log     = []
        self._queue   = queue.Queue(maxsize=60)
        self._running = False
        self._thread  = None
        self._path_video = None
        self._path_log   = None
        self.recording   = False

    def start(self):
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path_video = os.path.join(RECORDINGS_DIR, f"session_{ts}.mp4")
        self._path_log   = os.path.join(RECORDINGS_DIR, f"session_{ts}.json")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            self._path_video, fourcc, self.fps, (self.frame_w, self.frame_h))

        self._running = True
        self._thread  = threading.Thread(target=self._worker, daemon=True, name="Recorder")
        self._thread.start()
        self.recording = True
        print(f"[Recorder] Recording → {self._path_video}")

    def write(self, frame, tracks: List[Dict] = None,
              locked_track: Optional[Dict] = None,
              velocities: Tuple = (0.0, 0.0, 0.0),
              sensor_data: Optional[Dict] = None):
        """Queue a frame + metadata for async writing."""
        if not self.recording:
            return
        try:
            self._queue.put_nowait({
                "frame":        frame.copy(),
                "tracks":       tracks or [],
                "locked_id":    locked_track['track_id'] if locked_track else None,
                "velocities":   velocities,
                "sensor":       sensor_data or {},
                "timestamp":    time.time(),
            })
        except queue.Full:
            pass   # drop frame if queue full — never block main loop

    def stop(self):
        self.recording = False
        self._running  = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._writer:
            self._writer.release()
        # Write JSON log
        if self._log and self._path_log:
            with open(self._path_log, "w") as f:
                json.dump(self._log, f, indent=2)
            print(f"[Recorder] Log saved → {self._path_log}")
        print(f"[Recorder] Stopped — {len(self._log)} frames recorded")

    def _worker(self):
        while self._running or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            frame = item["frame"]

            # Resize if needed
            if frame.shape[1] != self.frame_w or frame.shape[0] != self.frame_h:
                frame = cv2.resize(frame, (self.frame_w, self.frame_h))

            # Stamp REC indicator on frame
            cv2.circle(frame, (self.frame_w - 30, 20), 8, (0, 0, 220), -1)
            cv2.putText(frame, "REC", (self.frame_w - 55, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)

            self._writer.write(frame)

            # Log metadata (no frame data — keep JSON small)
            self._log.append({
                "t":          round(item["timestamp"], 3),
                "locked_id":  item["locked_id"],
                "n_tracks":   len(item["tracks"]),
                "tracks":     [{"id": t["track_id"], "bbox": list(t["bbox"])}
                               for t in item["tracks"]],
                "vel":        list(item["velocities"]),
                "sensor":     {k: v for k, v in item["sensor"].items()
                               if k in ("roll","pitch","yaw","lidar_dist")},
            })
