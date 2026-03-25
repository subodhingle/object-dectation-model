"""
DeepSORT tracking module — GPU embedder when CUDA available
"""
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from typing import List, Tuple

_USE_GPU = torch.cuda.is_available()


class MultiTargetTracker:
    def __init__(self, max_age=30, n_init=3, max_iou_distance=0.7):
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            embedder="mobilenet",
            half=_USE_GPU,          # FP16 embedder on GPU
            embedder_gpu=_USE_GPU,  # run MobileNet on CUDA
        )
        self.tracks = []
        print(f"[Tracker] DeepSORT embedder on {'GPU (FP16)' if _USE_GPU else 'CPU'}")

    def update(self, detections: List[Tuple], frame: np.ndarray) -> List[dict]:
        """
        Args:
            detections: [(x1, y1, x2, y2, confidence, class_id), ...]
            frame: current BGR frame
        Returns:
            [{'track_id': int, 'bbox': (x1,y1,x2,y2), 'class': int}, ...]
        """
        deepsort_detections = []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            bbox = [x1, y1, x2 - x1, y2 - y1]
            deepsort_detections.append((bbox, conf, cls))

        tracks = self.tracker.update_tracks(deepsort_detections, frame=frame)

        self.tracks = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            self.tracks.append({
                'track_id': track.track_id,
                'bbox': (int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])),
                'class': track.get_det_class()
            })

        return self.tracks

    def get_track_by_id(self, track_id: int) -> dict:
        for track in self.tracks:
            if track['track_id'] == track_id:
                return track
        return None

    def get_closest_track(self, center_point: Tuple[int, int]) -> dict:
        if not self.tracks:
            return None
        min_dist = float('inf')
        closest  = None
        for track in self.tracks:
            x1, y1, x2, y2 = track['bbox']
            tc = ((x1 + x2) // 2, (y1 + y2) // 2)
            d  = np.hypot(tc[0] - center_point[0], tc[1] - center_point[1])
            if d < min_dist:
                min_dist = d
                closest  = track
        return closest
