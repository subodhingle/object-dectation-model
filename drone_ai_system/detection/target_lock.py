"""
Target locking system — Anti-Drone optical tracking + threat assessment.
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from detection.target_classes import TARGET_GROUPS, VISDRONE_CLASSES, COCO_CLASSES, THREAT_LEVEL
from tracking.optical_tracker import OpticalTracker, ThreatAssessor

ANTI_DRONE_MODE = "Anti-Drone"


class TargetLockSystem:
    def __init__(self):
        self.locked_track_id: Optional[int]        = None
        self.locked_class_ids: Optional[List[int]] = None
        self.lock_mode: str    = "AUTO"
        self.target_group: str = "Person"
        self.anti_drone: bool  = False
        self._optical  = OpticalTracker()
        self._threat   = ThreatAssessor()
        self._opt_bbox = None
        self._set_group("Person")

    def _set_group(self, group_name: str):
        self.target_group     = group_name
        self.locked_class_ids = TARGET_GROUPS.get(group_name, None)
        self.anti_drone       = (group_name == ANTI_DRONE_MODE)

    def select_target_group(self, group_name: str):
        self._set_group(group_name)
        self.locked_track_id = None
        self._optical.stop()
        self._threat.reset()
        print(f"[TargetLock] Group: {group_name}  anti-drone: {self.anti_drone}")

    def filter_detections(self, detections: List[Tuple]) -> List[Tuple]:
        if self.locked_class_ids is None:
            return detections
        return [d for d in detections if d[5] in self.locked_class_ids]

    def auto_lock(self, tracks: List[Dict], frame_w: int, frame_h: int) -> Optional[int]:
        if not tracks:
            return None
        cx, cy = frame_w // 2, frame_h // 2
        best_id, best_dist = None, float('inf')
        for t in tracks:
            x1, y1, x2, y2 = t['bbox']
            tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
            d = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
            if d < best_dist:
                best_dist, best_id = d, t['track_id']
        return best_id

    def click_lock(self, tracks: List[Dict], click_x: int, click_y: int) -> Optional[int]:
        for t in tracks:
            x1, y1, x2, y2 = t['bbox']
            if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                self.locked_track_id = t['track_id']
                print(f"[TargetLock] Click-locked ID: {self.locked_track_id}")
                return self.locked_track_id
        return None

    def lock(self, track_id: int):
        self.locked_track_id = track_id

    def unlock(self):
        self.locked_track_id = None
        self._optical.stop()
        self._threat.reset()
        self._opt_bbox = None
        print("[TargetLock] Unlocked")

    def validate(self, tracks: List[Dict]) -> bool:
        if self.locked_track_id is None:
            return False
        if self.anti_drone and self._optical.active:
            return True
        return any(t['track_id'] == self.locked_track_id for t in tracks)

    def get_locked_track(self, tracks: List[Dict]) -> Optional[Dict]:
        if self.locked_track_id is None:
            return None
        for t in tracks:
            if t['track_id'] == self.locked_track_id:
                return t
        return None

    def update_optical(self, frame: np.ndarray, locked_track: Optional[Dict]) -> Optional[Tuple]:
        if not self.anti_drone or self.locked_track_id is None:
            return None
        yolo_bbox = locked_track['bbox'] if locked_track else None
        if yolo_bbox and not self._optical.active:
            self._optical.seed(frame, yolo_bbox)
        opt_bbox = self._optical.update(frame, yolo_bbox)
        self._opt_bbox = opt_bbox
        best = yolo_bbox or opt_bbox
        if best:
            self._threat.update(best)
        return opt_bbox

    def get_optical_bbox(self) -> Optional[Tuple]:
        return self._opt_bbox if self._optical.active else None

    def get_threat(self, frame_w: int, frame_h: int) -> Dict:
        bbox = self._opt_bbox
        if bbox is None:
            return {"level": "---", "speed": 0.0, "heading": 0.0, "predicted": None, "velocity": (0.0, 0.0)}
        return {
            "level":     self._threat.threat_level(frame_w, frame_h, bbox),
            "speed":     self._threat.speed(),
            "heading":   self._threat.heading_deg(),
            "predicted": self._threat.predicted_pos(),
            "velocity":  self._threat.velocity(),
        }

    def draw_lock(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
        target = self.get_locked_track(tracks)
        if target is None:
            return frame
        x1, y1, x2, y2 = target['bbox']
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        size, color = 20, (0, 0, 255)
        for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (px, py), (px + dx*size, py), color, 3)
            cv2.line(frame, (px, py), (px, py + dy*size), color, 3)
        cv2.circle(frame, (cx, cy), 6, color, -1)
        cls_id   = target.get('class')
        cls_name = VISDRONE_CLASSES.get(cls_id, COCO_CLASSES.get(cls_id, f"cls{cls_id}"))
        cv2.putText(frame, f"LOCKED [{cls_name}] ID:{self.locked_track_id}",
                    (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, f"Target: {self.target_group}",
                    (frame.shape[1] - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        return frame


def choose_target_group() -> str:
    groups = list(TARGET_GROUPS.keys())
    print("\n┌──────────────────────────────────────────────┐")
    print("│         SELECT TARGET LOCK GROUP             │")
    print("├──────────────────────────────────────────────┤")
    for i, name in enumerate(groups, 1):
        ids    = TARGET_GROUPS[name]
        id_str = str(ids) if ids else "all"
        tag    = "  ← optical+threat" if name == ANTI_DRONE_MODE else ""
        print(f"│  {i}. {name:<22} classes: {id_str}{tag}")
    print("└──────────────────────────────────────────────┘")
    choice = input(f"\nEnter choice [1-{len(groups)}] (default=1): ").strip()
    try:
        idx = max(0, min(int(choice) - 1, len(groups) - 1))
    except ValueError:
        idx = 0
    selected = groups[idx]
    print(f"  → Locking onto: {selected}\n")
    return selected
