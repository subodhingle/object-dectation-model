"""
YOLO-based object detection + tracking module — GPU FP16.
Uses model.track(persist=True) — YOLO built-in ByteTrack.
Much faster than DeepSORT (no MobileNet embedder overhead).
Falls back to model.detect() when tracking not needed.
"""
import torch
from ultralytics import YOLO
import numpy as np
from typing import List, Tuple, Optional


class YOLODetector:
    def __init__(self, model_path: str, confidence: float = 0.35, device: str = "cuda"):
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        if self.device == "cpu" and device == "cuda":
            print("[YOLODetector] CUDA not available, falling back to CPU")

        # Auto-download if model file missing
        from pathlib import Path
        model_source = str(model_path) if Path(model_path).exists() else model_path
        self.model      = YOLO(model_source)
        self.confidence = confidence
        self.half       = (self.device == "cuda")

        if self.device == "cuda":
            print(f"[YOLODetector] FP16 on {torch.cuda.get_device_name(0)}")
        else:
            print("[YOLODetector] FP32 on CPU")

    def detect(self, frame: np.ndarray,
               target_classes: List[int] = None) -> List[Tuple]:
        """
        Standard detection (no tracking).
        Returns [(x1, y1, x2, y2, confidence, class_id), ...]
        """
        results = self.model(frame, conf=self.confidence, device=self.device,
                             half=self.half, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                if target_classes is None or cls in target_classes:
                    detections.append((int(x1), int(y1), int(x2), int(y2), conf, cls))
        return detections

    def track(self, frame: np.ndarray,
              target_classes: List[int] = None) -> List[dict]:
        """
        YOLO built-in ByteTrack — returns tracks with persistent IDs.
        Much faster than DeepSORT — no separate embedder needed.
        Returns [{'track_id': int, 'bbox': (x1,y1,x2,y2), 'class': int, 'conf': float}, ...]
        """
        results = self.model.track(frame, conf=self.confidence, device=self.device,
                                   half=self.half, persist=True, verbose=False)
        tracks = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls  = int(box.cls[0])
                if target_classes is not None and cls not in target_classes:
                    continue
                conf     = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0].cpu().numpy())
                track_id = int(box.id[0]) if box.id is not None else -1
                tracks.append({
                    'track_id': track_id,
                    'bbox':     (x1, y1, x2, y2),
                    'class':    cls,
                    'conf':     conf,
                })
        return tracks

    def detect_persons(self, frame: np.ndarray) -> List[Tuple]:
        return self.detect(frame, target_classes=[0])

    def detect_drones(self, frame: np.ndarray) -> List[Tuple]:
        return self.detect(frame)
