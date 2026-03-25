"""
Face detection and recognition module
"""
import cv2
import face_recognition
import numpy as np
import os
import pickle
from typing import List, Tuple


class FaceDetector:
    def __init__(self, known_faces_path: str = "data/known_faces/", tolerance: float = 0.6):
        self.known_faces_path = known_faces_path
        self.tolerance = tolerance
        self.known_face_encodings = []
        self.known_face_names = []
        self._load_known_faces()

    def _load_known_faces(self):
        if not os.path.exists(self.known_faces_path):
            os.makedirs(self.known_faces_path)
            return

        encoding_file = os.path.join(self.known_faces_path, "encodings.pkl")
        if os.path.exists(encoding_file):
            with open(encoding_file, 'rb') as f:
                data = pickle.load(f)
                self.known_face_encodings = data['encodings']
                self.known_face_names     = data['names']
            print(f"[FaceDetector] Loaded {len(self.known_face_names)} known faces")

    def recognize_faces(self, frame: np.ndarray) -> List[Tuple]:
        """
        Returns list of ((top, right, bottom, left), name) for each face found.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        results = []
        for loc, enc in zip(locations, encodings):
            name = "Unknown"
            if self.known_face_encodings:
                matches    = face_recognition.compare_faces(self.known_face_encodings, enc, self.tolerance)
                distances  = face_recognition.face_distance(self.known_face_encodings, enc)
                best       = int(np.argmin(distances))
                if matches[best]:
                    name = self.known_face_names[best]
            results.append((loc, name))
        return results

    def add_known_face(self, frame: np.ndarray, name: str) -> bool:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb)
        if not encs:
            print("[FaceDetector] No face found in image")
            return False

        self.known_face_encodings.append(encs[0])
        self.known_face_names.append(name)

        enc_file = os.path.join(self.known_faces_path, "encodings.pkl")
        with open(enc_file, 'wb') as f:
            pickle.dump({'encodings': self.known_face_encodings,
                         'names':     self.known_face_names}, f)
        print(f"[FaceDetector] Added face: {name}")
        return True
