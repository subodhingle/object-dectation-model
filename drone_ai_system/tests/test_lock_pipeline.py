import sys
sys.path.insert(0, 'drone_ai_system')
from detection.nanodet_detector import NanoDetDetector
from detection.yolo_detector import YOLODetector
from tracking.deep_sort_tracker import MultiTargetTracker
from detection.target_lock import TargetLockSystem
from tracking.kalman_bbox import BBoxKalmanFilter
from config.settings import YOLO_MODEL, NANODET_MODEL, CONFIDENCE_THRESHOLD, DEVICE, DETECTOR_BACKEND
import numpy as np, cv2

# Real camera frame simulation — person-sized white rectangle
frame = np.zeros((720, 1280, 3), dtype=np.uint8)
cv2.rectangle(frame, (500, 150), (700, 650), (180, 180, 180), -1)   # tall person shape
cv2.rectangle(frame, (520, 100), (680, 200), (160, 160, 160), -1)   # head

print(f'Detector backend: {DETECTOR_BACKEND}')
if DETECTOR_BACKEND == "nanodet":
    det = NanoDetDetector(NANODET_MODEL, 0.25, DEVICE)
else:
    det = YOLODetector(YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE)

trk    = MultiTargetTracker(30, 3, 0.7)
lock   = TargetLockSystem()
lock.select_target_group('All Objects')
kalman = BBoxKalmanFilter()

print('Running 6 detection frames...')
for i in range(6):
    dets   = det.detect(frame)
    tracks = trk.update(dets, frame)
    filtered = lock.filter_detections(dets)
    print(f'  Frame {i+1}: dets={len(dets)} tracks={len(tracks)} filtered={len(filtered)}')
    if dets:
        print(f'    Sample det: {dets[0]}')
    if not lock.validate(tracks) and filtered:
        tid = lock.auto_lock(tracks, 1280, 720)
        if tid:
            lock.lock(tid)
            print(f'  Auto-locked ID: {tid}')
    locked = lock.get_locked_track(tracks)
    if locked:
        smoothed = kalman.update(locked['bbox'])
        print(f'  Locked: ID={locked["track_id"]} bbox={locked["bbox"]} smoothed={smoothed}')
    else:
        print(f'  No confirmed track yet (DeepSORT needs n_init=3 hits)')
print('Pipeline test done')
