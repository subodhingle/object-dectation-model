# Detection and Target Locking — Technical Report

---

## Overview

The system uses a 5-stage pipeline to go from raw camera frame
to a locked, smoothed, follow-ready target:

```
Camera Frame
    |
    v
[1] YOLO Detection      -- finds all objects, assigns class + confidence
    |
    v
[2] ByteTrack           -- assigns persistent track IDs across frames
    |
    v
[3] ReID Memory         -- restores original IDs when target re-enters frame
    |
    v
[4] Target Lock System  -- decides WHICH track to follow
    |
    v
[5] Kalman Filter       -- smooths the locked bbox before PID sees it
    |
    v
PID Controller          -- computes velocity commands
```

---

## Stage 1 — YOLO Object Detection

### What it does
YOLOv8s runs on every frame in a background thread.
It scans the entire 1280x720 image and outputs a list of detected objects.

### How it works internally
YOLOv8 is an anchor-free single-shot detector with three components:

```
Input frame (1280x720)
    |
    v
Backbone (CSPDarknet)     -- extracts feature maps at 3 scales
    |                        (80x80, 40x40, 20x20 grid cells)
    v
Neck (PAN-FPN)            -- fuses multi-scale features
    |
    v
Head (Decoupled)          -- predicts for each grid cell:
                             - bounding box (cx, cy, w, h)
                             - objectness score
                             - class probabilities (10 classes)
    |
    v
NMS (Non-Max Suppression) -- removes duplicate boxes
    |
    v
Output: [(x1,y1,x2,y2, confidence, class_id), ...]
```

### Confidence threshold
Only detections with confidence >= 0.35 are kept.
Lower = more detections (more false positives).
Higher = fewer detections (may miss objects).

### FP16 inference
The model runs in FP16 (half precision) on the RTX 3050.
This halves VRAM usage and roughly doubles throughput vs FP32.
The `half=True` flag is passed to the inference call — NOT to
`model.half()` which breaks YOLO's internal layer fusion.

### Output per detection
```
(x1, y1, x2, y2, confidence, class_id)
  |    |    |    |     |          |
  |    |    |    |     |          +-- 0=person, 1=bicycle, 2=car, ...
  |    |    |    |     +------------- 0.0 to 1.0
  +----+----+----+------------------- pixel coordinates in camera space
```

---

## Stage 2 — ByteTrack (ID Assignment)

### What it does
ByteTrack assigns a persistent integer ID to each detected object
and maintains that ID across frames even when the object moves.

### How it works
ByteTrack uses two-stage matching:

```
Frame N detections
    |
    v
Stage 1: Match high-confidence detections (conf > 0.5)
         to existing tracks using IoU (Intersection over Union)
    |
    v
Stage 2: Match low-confidence detections (0.1 < conf < 0.5)
         to unmatched tracks (catches partially occluded objects)
    |
    v
Kalman filter (internal) predicts where each track should be
    |
    v
Hungarian algorithm assigns detections to tracks optimally
    |
    v
Output: track_id assigned to each detection
```

### Why ByteTrack instead of DeepSORT
DeepSORT uses a MobileNet neural network to extract appearance
embeddings (~8ms per frame extra). ByteTrack uses only IoU
(bounding box overlap) which is ~0.1ms. For a drone camera with
smooth motion, IoU matching is sufficient and much faster.

### Track lifecycle
```
Detection appears    --> "tentative" track (not yet confirmed)
3 consecutive hits   --> "confirmed" track (gets stable ID)
30 frames no match   --> track deleted
```

---

## Stage 3 — ReID Memory (Persistent IDs)

### Problem it solves
When a person walks out of frame and comes back, ByteTrack assigns
a NEW track ID (e.g. was ID 1, now becomes ID 5).
This breaks the lock — the system thinks it's a different person.

### How ReID fixes it
For every confirmed track, a color histogram is extracted from the
person's bounding box crop:

```
Person crop (any size)
    |
    v
Resize to HSV color space
    |
    v
2D histogram: 16 hue bins x 16 saturation bins = 256 values
    |
    v
L2 normalize
    |
    v
Store as "appearance signature" for this ID
```

When a NEW track ID appears:
```
New track detected
    |
    v
Extract its color histogram
    |
    v
Compare against ALL stored histograms using Pearson correlation
    |
    v
Best match >= 0.75 threshold?
    |
    +-- YES --> Remap new ID to original ID (person recognized)
    |
    +-- NO  --> Assign next available ID (new person)
```

### EMA update
The stored histogram is updated every frame using exponential
moving average (80% old + 20% new). This adapts to lighting
changes and pose variation without losing the identity.

### Memory window
Histograms are kept for 120 seconds. After that they expire.
If a person returns after 2 minutes, they get a new ID.

---

## Stage 4 — Target Lock System

### What it does
Decides which of the tracked objects the drone should follow.
Supports three locking modes.

### Mode 1: Auto-lock
Automatically locks onto the track closest to the frame center.

```
All confirmed tracks
    |
    v
Filter by target group (Person / Vehicle / Two-Wheeler / All)
    |
    v
For each track: distance = sqrt((cx - frame_cx)^2 + (cy - frame_cy)^2)
    |
    v
Lock onto track with minimum distance to center
```

Auto-lock only triggers when nothing is currently locked.
Once locked, it stays locked until the target disappears for
more than 30 frames (MAX_AGE).

### Mode 2: Click-to-lock (manual)
User clicks on the video frame. The click coordinates are
scaled from screen resolution back to camera resolution:

```
Screen click (x_screen, y_screen)
    |
    v
Scale: x_cam = x_screen * cam_w / screen_w
       y_cam = y_screen * cam_h / screen_h
    |
    v
Check each track: is (x_cam, y_cam) inside bbox?
    |
    v
Lock onto matching track
```

This was a critical bug fix — without the coordinate scaling,
clicks in fullscreen mode were completely wrong.

### Mode 3: Remote lock (UDP)
Any device on the network can send:
```json
{"cmd": "lock", "track_id": 3}
```
The system locks onto that specific track ID.

### Target group filtering
Before locking, detections are filtered by class:

| Group | Class IDs | Objects |
|-------|-----------|---------|
| Person | [0, 1] | pedestrian, people |
| Vehicle | [3, 4, 5, 8] | car, van, truck, bus |
| Two-Wheeler | [2, 6, 7, 9] | bicycle, tricycle, motor |
| Anti-Drone | None | all classes |
| All Objects | None | all classes |

### Lock validation
Every frame, the system checks if the locked track is still alive:
```
locked_track_id = 2
    |
    v
Is track ID 2 in current frame's track list?
    |
    +-- YES --> lock is valid, continue following
    |
    +-- NO  --> lock lost
                  |
                  +-- Anti-Drone mode? --> optical flow takes over
                  |
                  +-- Normal mode? --> unlock, trigger reacquire spinner
```

### Anti-Drone mode (optical flow fallback)
When target group = "Anti-Drone", a Lucas-Kanade optical flow
tracker activates alongside YOLO:

```
On lock: extract Shi-Tomasi corner features inside target bbox
    |
    v
Each frame: track those feature points with pyramidal LK flow
    |
    v
Derive new bbox from centroid of surviving points
    |
    v
If YOLO detects target: re-seed optical tracker (refresh points)
If YOLO misses target:  optical flow maintains bbox independently
    |
    v
If < 4 feature points survive: lock declared lost
```

This keeps the lock alive through partial occlusions and fast
motion where YOLO might miss a frame.

---

## Stage 5 — Kalman Filter (Bbox Smoothing)

### Problem it solves
Even on a stationary target, YOLO's bounding box jumps 3-8 pixels
per frame due to detection noise. Without smoothing, the PID
controller reacts to this noise and causes oscillation.

### How it works
An 8-state constant-velocity Kalman filter:

```
State vector: [cx, cy, w, h, vcx, vcy, vw, vh]
               center    size    velocities

Measurement:  [cx, cy, w, h]   (from YOLO each frame)
```

Each frame:
```
1. PREDICT: x_pred = F * x_prev   (where will bbox be next frame?)
            P_pred = F * P * F^T + Q

2. UPDATE:  y = z - H * x_pred    (innovation = actual - predicted)
            K = P * H^T * S^-1    (Kalman gain)
            x = x_pred + K * y    (corrected state)
            P = (I - K*H) * P_pred

3. OUTPUT:  convert state back to (x1, y1, x2, y2)
```

### Prediction when target is lost
If YOLO misses the target for a few frames, the Kalman filter
predicts where the target should be based on its last known
velocity. This prevents the lock box from jumping to (0,0)
during brief detection gaps.

---

## Complete Flow Example

```
Frame 640 arrives from camera
    |
    v
YOLO detects: person at (450,180,620,540) conf=0.87
              car    at (800,300,950,420) conf=0.72
    |
    v
ByteTrack: person = track_id 7 (was 7 last frame, IoU match)
           car    = track_id 3 (was 3 last frame, IoU match)
    |
    v
ReID: track 7 maps to original ID 1 (person seen before)
      track 3 maps to original ID 3 (car, first time)
    |
    v
Target group = "Person" -> filter: keep only [0,1] classes
    Remaining: person ID 1
    |
    v
Lock system: ID 1 already locked? YES -> validate
    Is ID 1 in current tracks? YES -> lock valid
    |
    v
Kalman update: raw bbox (450,180,620,540)
               smoothed  (452,182,618,538)  <- 2px smoothing
    |
    v
PID: error_x = (535 - 640) / 640 = -0.164  (target left of center)
     error_y = (360 - 360) / 360 =  0.000  (target vertically centered)
     error_dist = 0.15 - (168*358)/(1280*720) = 0.15 - 0.065 = +0.085
    |
    v
PID output: yaw = -0.21 (rotate left)
            fwd = +0.12 (move forward, target too small)
            vert = 0.00 (no vertical correction needed)
    |
    v
MAVLink: send_velocity(fwd=0.12, vy=0, vz=0, yaw=-0.21)
```

---

## Summary Table

| Stage | Component | Purpose | Latency |
|-------|-----------|---------|---------|
| 1 | YOLOv8s FP16 | Detect objects + classes | 29.8ms |
| 2 | ByteTrack | Assign track IDs | ~70ms (combined with YOLO) |
| 3 | ReID Memory | Restore IDs on re-entry | 0.37ms |
| 4 | TargetLockSystem | Choose which track to follow | <0.1ms |
| 5 | Kalman Filter | Smooth bbox coordinates | 0.05ms |
| 6 | PID Controller | Compute velocity commands | 0.006ms |
