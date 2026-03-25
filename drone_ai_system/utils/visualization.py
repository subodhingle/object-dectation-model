"""
Visualization utilities
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple


class Visualizer:
    def __init__(self, display_fps: bool = True):
        """
        Initialize visualizer
        
        Args:
            display_fps: Whether to display FPS counter
        """
        self.display_fps = display_fps
        self.fps = 0
        self.frame_count = 0
        self.start_time = cv2.getTickCount()
    
    def draw_detections(self, frame: np.ndarray, detections: List[Tuple], 
                       color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw detection bounding boxes
        
        Args:
            frame: Input frame
            detections: List of detections [(x1, y1, x2, y2, conf, class), ...]
            color: Box color (B, G, R)
        
        Returns:
            Frame with drawn boxes
        """
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"Class {cls}: {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame
    
    def draw_tracks(self, frame: np.ndarray, tracks: List[Dict],
                   color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
        """
        Draw tracking information
        
        Args:
            frame: Input frame
            tracks: List of tracks from tracker
            color: Box color (B, G, R)
        
        Returns:
            Frame with drawn tracks
        """
        for track in tracks:
            track_id = track['track_id']
            x1, y1, x2, y2 = track['bbox']
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label = f"ID: {track_id}"
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        return frame
    
    def draw_faces(self, frame: np.ndarray, faces: List[Tuple],
                  color: Tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
        """
        Draw face recognition results
        
        Args:
            frame: Input frame
            faces: List of (location, name) tuples
            color: Box color (B, G, R)
        
        Returns:
            Frame with drawn face boxes
        """
        for location, name in faces:
            top, right, bottom, left = location
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
    
    def draw_target_info(self, frame: np.ndarray, target_bbox: Tuple[int, int, int, int],
                        velocities: Tuple[float, float, float]) -> np.ndarray:
        """
        Draw target following information
        
        Args:
            frame: Input frame
            target_bbox: Target bounding box
            velocities: (yaw, forward, vertical) velocities
        
        Returns:
            Frame with target info
        """
        x1, y1, x2, y2 = target_bbox
        
        # Draw target box in different color
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, "TARGET", (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw velocity info
        yaw, forward, vertical = velocities
        info_text = [
            f"Yaw: {yaw:.2f}",
            f"Forward: {forward:.2f}",
            f"Vertical: {vertical:.2f}"
        ]
        
        y_offset = 30
        for text in info_text:
            cv2.putText(frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        return frame
    
    def draw_crosshair(self, frame: np.ndarray) -> np.ndarray:
        """Draw crosshair at frame center"""
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Draw crosshair
        cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
        cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
        
        return frame
    
    def update_fps(self, frame: np.ndarray) -> np.ndarray:
        """Calculate and draw FPS"""
        self.frame_count += 1
        
        if self.frame_count >= 30:
            end_time = cv2.getTickCount()
            time_diff = (end_time - self.start_time) / cv2.getTickFrequency()
            self.fps = self.frame_count / time_diff
            self.frame_count = 0
            self.start_time = cv2.getTickCount()
        
        if self.display_fps:
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (frame.shape[1] - 150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
