"""
Lightweight Re-ID Memory — persistent person IDs across re-entries.
Uses color histogram comparison only — ~0.3ms per frame, no neural network.

When a person leaves and re-enters, their original ID is restored if
their color histogram matches a stored one above the threshold.
"""
import cv2
import numpy as np
from typing import List, Dict, Optional
import time


class ReIDMemory:
    def __init__(self, similarity_threshold: float = 0.75,
                       max_age_seconds: float = 120.0):
        self.threshold = similarity_threshold
        self.max_age   = max_age_seconds

        # {original_id: {'hist': np.array, 'last_seen': float}}
        self._memory: Dict[int, dict] = {}
        # {current_tracker_id: original_id}
        self._id_map: Dict[int, int] = {}
        self._next_id = 1

    def _histogram(self, frame: np.ndarray, bbox: tuple) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0,180, 0,256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(cv2.compareHist(
            a.reshape(16,16).astype(np.float32),
            b.reshape(16,16).astype(np.float32),
            cv2.HISTCMP_CORREL
        ))

    def _cleanup(self):
        now = time.time()
        stale = [k for k, v in self._memory.items()
                 if now - v['last_seen'] > self.max_age]
        for k in stale:
            del self._memory[k]

    def update(self, tracks: List[dict], frame: np.ndarray) -> List[dict]:
        self._cleanup()
        now = time.time()
        active = {t['track_id'] for t in tracks}
        # Remove stale remaps
        for tid in list(self._id_map):
            if tid not in active:
                del self._id_map[tid]

        result = []
        for track in tracks:
            tid  = track['track_id']
            bbox = track['bbox']

            if tid in self._id_map:
                orig = self._id_map[tid]
                # Lightweight EMA update of histogram
                hist = self._histogram(frame, bbox)
                if hist is not None and orig in self._memory:
                    self._memory[orig]['hist'] = (
                        0.8 * self._memory[orig]['hist'] + 0.2 * hist)
                    self._memory[orig]['last_seen'] = now
                result.append(dict(track, track_id=orig))
                continue

            # New tracker ID — try to match memory
            hist = self._histogram(frame, bbox)
            matched = None
            if hist is not None:
                best_sim, best_id = 0.0, None
                assigned = set(self._id_map.values())
                for orig, mem in self._memory.items():
                    if orig in assigned:
                        continue
                    sim = self._similarity(hist, mem['hist'])
                    if sim > best_sim:
                        best_sim, best_id = sim, orig
                if best_sim >= self.threshold:
                    matched = best_id

            orig = matched if matched is not None else self._next_id
            if matched is None:
                self._next_id += 1

            self._id_map[tid] = orig
            if hist is not None:
                self._memory[orig] = {'hist': hist, 'last_seen': now}

            result.append(dict(track, track_id=orig))
        return result

    def reset(self):
        self._memory.clear()
        self._id_map.clear()
        self._next_id = 1
