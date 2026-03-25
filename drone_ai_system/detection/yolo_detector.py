"""
YOLO-based object detection module — GPU + FP16 optimized
"""
import torch
from ultralytics import YOLO
import numpy as np
from typing import List, Tuple


class YOLODetector:
    def __init__(self, model_path: str, confidence: float = 0.5, device: str = "cuda"):
        # Auto-fallback to CPU if CUDA not available
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        if self.device == "cpu" and device == "cuda":
            print("[YOLODetector] CUDA not available, falling back to CPU")

        self.model      = YOLO(model_path)
        self.confidence = confidence
        self.half       = (self.device == "cuda")   # FP16 only on GPU

        if self.device == "cuda":
            print(f"[YOLODetector] Running FP16 on {torch.cuda.get_device_name(0)}")
        else:
            print("[YOLODetector] Running FP32 on CPU")

    def detect(self, frame: np.ndarray, target_classes: List[int] = None) -> List[Tuple]:
        """
        Returns list of (x1, y1, x2, y2, confidence, class_id)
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

    def detect_drones(self, frame: np.ndarray, drone_class_id: int = 0) -> List[Tuple]:
        return self.detect(frame, target_classes=[drone_class_id])

    def detect_persons(self, frame: np.ndarray, person_class_id: int = 0) -> List[Tuple]:
        return self.detect(frame, target_classes=[person_class_id])
