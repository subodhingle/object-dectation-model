"""
Face Detector — Phase 4, Component 1
======================================
Input : cropped person BGR image (numpy array)
Output: list of face bounding boxes [(x1, y1, x2, y2), ...]

Strategy:
  Primary   — OpenCV DNN SSD face detector (res10_300x300_ssd, ships with cv2)
  Fallback  — OpenCV Haar cascade (always available, zero extra install)

Both run on CPU in ~1-3ms per crop, non-blocking.
"""
import cv2
import numpy as np
import os
import urllib.request
from typing import List, Tuple


# ── DNN model URLs (OpenCV model zoo) ────────────────────────────────────────
_PROTO_URL  = ("https://raw.githubusercontent.com/opencv/opencv/master/"
               "samples/dnn/face_detector/deploy.prototxt")
_MODEL_URL  = ("https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
               "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel")

_MODEL_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "data", "face_models")
_PROTO_PATH = os.path.join(_MODEL_DIR, "deploy.prototxt")
_MODEL_PATH = os.path.join(_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")


def _download_dnn_model() -> bool:
    """Download SSD face detector weights if not present. Returns True on success."""
    os.makedirs(_MODEL_DIR, exist_ok=True)
    try:
        if not os.path.exists(_PROTO_PATH):
            print("[FaceDetector] Downloading deploy.prototxt …")
            urllib.request.urlretrieve(_PROTO_URL, _PROTO_PATH)
        if not os.path.exists(_MODEL_PATH):
            print("[FaceDetector] Downloading SSD face model (~2.7 MB) …")
            urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        return True
    except Exception as e:
        print(f"[FaceDetector] Download failed: {e} — falling back to Haar")
        return False


class FaceDetectorCV:
    """
    Lightweight OpenCV-based face detector.
    Uses DNN SSD when weights are available, Haar cascade otherwise.
    Designed to run on person crops — fast, no extra dependencies.
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self.conf_thresh = confidence_threshold
        self._net        = None
        self._haar       = None
        self._mode       = "none"
        self._init()

    def _init(self):
        # Try DNN SSD first
        if _download_dnn_model():
            try:
                self._net  = cv2.dnn.readNetFromCaffe(_PROTO_PATH, _MODEL_PATH)
                self._mode = "dnn"
                print("[FaceDetector] DNN SSD face detector ready")
                return
            except Exception as e:
                print(f"[FaceDetector] DNN load failed: {e}")

        # Haar fallback
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.exists(haar_path):
            self._haar = cv2.CascadeClassifier(haar_path)
            self._mode = "haar"
            print("[FaceDetector] Haar cascade face detector ready (fallback)")
        else:
            print("[FaceDetector] WARNING: No face detector available")

    def detect(self, person_crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a person crop.

        Args:
            person_crop: BGR image of the person bounding box region

        Returns:
            List of (x1, y1, x2, y2) face boxes in crop-local coordinates
        """
        if person_crop is None or person_crop.size == 0:
            return []

        h, w = person_crop.shape[:2]
        if h < 20 or w < 20:
            return []

        if self._mode == "dnn":
            return self._detect_dnn(person_crop, w, h)
        elif self._mode == "haar":
            return self._detect_haar(person_crop)
        return []

    def _detect_dnn(self, img: np.ndarray, w: int, h: int) -> List[Tuple]:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0)
        )
        self._net.setInput(blob)
        detections = self._net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.conf_thresh:
                continue
            x1 = max(0, int(detections[0, 0, i, 3] * w))
            y1 = max(0, int(detections[0, 0, i, 4] * h))
            x2 = min(w, int(detections[0, 0, i, 5] * w))
            y2 = min(h, int(detections[0, 0, i, 6] * h))
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                faces.append((x1, y1, x2, y2))
        return faces

    def _detect_haar(self, img: np.ndarray) -> List[Tuple]:
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
        )
        faces = []
        if len(rects):
            for (x, y, fw, fh) in rects:
                faces.append((x, y, x + fw, y + fh))
        return faces

    @property
    def mode(self) -> str:
        return self._mode
