# Intelligent Drone System — Real-Time Object Detection and Autonomous Tracking

## Abstract

This report presents the design and implementation of an intelligent drone system capable of real-time object detection and autonomous target tracking. The system integrates a fine-tuned YOLOv8 deep learning model with a multi-axis PID control system, DeepSORT multi-object tracker, Lucas-Kanade optical flow, and a MAVLink command interface. The system runs on an NVIDIA RTX 3050 GPU with FP16 inference, achieving real-time performance suitable for edge deployment. Sensor fusion from gyroscope and LiDAR data provides additional stability and situational awareness.

---

## 1. System Overview

The system is structured as a modular pipeline:

```
Camera Input
    │
    ▼
VideoStream (MJPG, 1280×720 @ 30fps, background thread)
    │
    ├──► Display Thread (zero-copy latest frame, full FPS)
    │
    └──► Detection Thread (background, non-blocking)
              │
              ▼
         YOLOv8s (FP16, CUDA) ──► DeepSORT Tracker
              │
              ▼
         TargetLockSystem ──► FollowEngine (PID)
              │                     │
              ▼                     ▼
         OpticalTracker       MAVLink Commands
         (Anti-Drone mode)    (velocity setpoints)
              │
              ▼
         SensorHub (Gyro + LiDAR @ 50Hz)
              │
              ▼
         HUD Compositor (OpenCV overlay)
```

The camera capture and display run at full frame rate (30fps). YOLO inference runs in a separate background thread and never blocks the display loop. The latest detection results are shared via a thread-safe lock, so the display always shows the newest frame regardless of inference speed.

---

## 2. Object Detection — Fine-Tuned YOLOv8

### 2.1 Model Selection

YOLOv8s (small variant) was selected as the base model. Compared to YOLOv8n (nano), it provides significantly better accuracy on small aerial objects while remaining fast enough for real-time inference on the RTX 3050.

| Model    | Parameters | mAP50 (COCO) | Inference (RTX 3050 FP16) |
|----------|-----------|--------------|--------------------------|
| YOLOv8n  | 3.2M      | 37.3         | ~8ms                     |
| YOLOv8s  | 11.2M     | 44.9         | ~12ms                    |
| YOLOv8m  | 25.9M     | 50.2         | ~25ms                    |

YOLOv8s was chosen as the optimal balance point.

### 2.2 Dataset — VisDrone2019-DET

The model is fine-tuned on the VisDrone2019-DET dataset, a large-scale benchmark for drone-view object detection.

| Split | Images | Annotations |
|-------|--------|-------------|
| Train | 6,471  | ~390,000    |
| Val   | 548    | ~33,000     |
| Test  | 1,580  | ~58,000     |

**10 classes:** pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor

VisDrone presents unique challenges: extreme object density, small object sizes (many objects occupy <0.1% of frame area), and aerial perspective distortion — making it ideal for training a drone-mounted detection system.

### 2.3 Training Configuration

```python
Model      : yolov8s.pt (pretrained COCO weights)
Epochs     : 100 (early stopping patience=30)
Image size : 640×640
Batch size : 4 (RTX 3050 4GB VRAM, FP16)
Optimizer  : AdamW  lr=0.01
Device     : CUDA 0 (RTX 3050)
FP16       : True (mixed precision)
```

**Augmentation strategy** (tuned for aerial imagery):
- Mosaic augmentation (1.0) — critical for small object detection
- MixUp (0.1) and Copy-Paste (0.1)
- HSV jitter, scale (0.5), horizontal flip (0.5)
- Vertical flip and rotation disabled — aerial images have consistent orientation

### 2.4 GPU Optimization

FP16 inference is enabled via the `half=True` parameter passed directly to the inference call (not `model.half()` which conflicts with YOLO's internal layer fusion):

```python
results = self.model(frame, conf=self.confidence,
                     device=self.device, half=self.half, verbose=False)
```

This halves VRAM usage and approximately doubles inference throughput on the RTX 3050.

---

## 3. Multi-Object Tracking — DeepSORT

### 3.1 Architecture

DeepSORT (Deep Simple Online and Realtime Tracking) extends the SORT algorithm with a deep appearance descriptor. It combines:

- **Kalman Filter** — predicts track state (position, velocity) between detections
- **MobileNet embedder** — extracts 128-dim appearance features per detection
- **Hungarian algorithm** — solves the assignment problem between tracks and detections

```python
self.tracker = DeepSort(
    max_age=30,           # frames to keep track without detection
    n_init=3,             # detections needed to confirm a track
    max_iou_distance=0.7,
    embedder="mobilenet",
    half=True,            # FP16 embedder
    embedder_gpu=True,    # MobileNet on CUDA
)
```

### 3.2 Track Output Format

Each confirmed track returns:
```python
{
    'track_id': int,              # persistent ID across frames
    'bbox':     (x1, y1, x2, y2),# pixel coordinates
    'class':    int               # VisDrone class ID
}
```

The Kalman Filter inside DeepSORT provides smooth bbox predictions even when YOLO misses a detection, acting as a first layer of tracking robustness.

---

## 4. Error Calculation Module

The positional error between the detected object center and the frame center is computed as a normalized value in the range [-1, 1]:

```python
# Horizontal error (yaw axis)
error_x = ((x1 + x2) / 2 - frame_width  / 2) / (frame_width  / 2)

# Vertical error (throttle axis)
error_y = ((y1 + y2) / 2 - frame_height / 2) / (frame_height / 2)

# Distance error (forward/pitch axis) — area-based approximation
target_area = (x2 - x1) * (y2 - y1)
frame_area  = frame_width * frame_height
error_dist  = 0.15 - (target_area / frame_area)  # desired: 15% of frame
```

The distance error uses bounding box area as a proxy for depth — as the target moves closer, its bounding box grows, reducing `error_dist` toward zero. The 15% threshold represents the desired following distance.

### 4.1 Dead Zone

A dead zone of ±8% of frame width/height suppresses micro-corrections when the target is near-centered, preventing oscillation:

```python
DEADZONE = 0.08

if abs(err_x) < DEADZONE and abs(err_y) < DEADZONE:
    status = "CENTERED"   # no velocity command issued
```

---

## 5. PID Controller

### 5.1 Design

Three independent PID controllers handle the three movement axes:

| Axis     | Error Signal | Output       | Kp  | Kd   |
|----------|-------------|--------------|-----|------|
| Yaw      | error_x     | yaw velocity | 0.5 | 0.10 |
| Forward  | error_dist  | fwd velocity | 0.3 | 0.05 |
| Vertical | error_y     | vert velocity| 0.4 | 0.08 |

```python
class PIDController:
    def compute(self, error: float) -> float:
        dt           = max(current_time - self.prev_time, 0.01)
        p_term       = self.kp * error
        derivative   = (error - self.prev_error) / dt
        d_term       = self.kd * derivative
        self.integral += error * dt
        i_term       = self.ki * self.integral
        return p_term + d_term + i_term
```

All outputs are clamped to [-1.0, 1.0] before being sent as velocity setpoints.

### 5.2 Stability Features

- **Derivative term** — dampens overshoot and oscillation
- **Dead zone** — eliminates micro-jitter near center
- **Output clamping** — prevents actuator saturation
- **PID reset on unlock** — prevents integral windup carrying over between targets
- **dt floor at 10ms** — prevents division-by-zero on fast loops

---

## 6. Anti-Drone Optical Tracking

For fast-moving aerial targets, YOLO's ~12ms inference latency can cause the tracker to lose lock between frames. The optical flow subsystem bridges this gap.

### 6.1 Lucas-Kanade Sparse Optical Flow

On target lock, Shi-Tomasi corner features are extracted inside the target bounding box:

```python
pts = cv2.goodFeaturesToTrack(roi, maxCorners=80,
                               qualityLevel=0.2, minDistance=5)
```

Each frame, these feature points are tracked using pyramidal Lucas-Kanade:

```python
new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
    prev_gray, gray, points, None,
    winSize=(21,21), maxLevel=3
)
```

The new bounding box is derived from the centroid of surviving feature points. If fewer than 4 points survive, the lock is declared lost.

### 6.2 YOLO-Optical Fusion

- When YOLO detects the target: optical tracker is re-seeded every 1.5 seconds
- When YOLO misses the target: optical flow maintains the bbox independently
- This hybrid approach keeps lock through partial occlusions and fast motion

### 6.3 Threat Assessment

The `ThreatAssessor` maintains a 12-frame velocity history to compute:

```
speed (px/s) = hypot(vx, vy)
heading (deg) = atan2(vy, vx)
predicted_pos = current_pos + velocity × (frames_ahead / fps)
```

Threat classification:
- **HIGH** — speed > 80px/s AND size > 2% of frame AND closing toward center
- **MED** — speed > 30px/s OR size > 1% of frame
- **LOW** — otherwise

---

## 7. Sensor Integration — Gyroscope and LiDAR

### 7.1 SensorHub Architecture

The `SensorHub` runs at 50Hz in a dedicated thread with three source modes:

| Mode      | Source                          | Data                              |
|-----------|---------------------------------|-----------------------------------|
| MAVLink   | FC ATTITUDE + DISTANCE_SENSOR   | Full IMU + rangefinder            |
| Serial    | TFmini-S (0x59 0x59 protocol)   | LiDAR distance only               |
| Simulated | Sine-wave generator             | All fields (for testing)          |

### 7.2 Gyroscope Data

From MAVLink `ATTITUDE` messages:
- Roll, Pitch, Yaw (degrees)
- Angular rates: rollspeed, pitchspeed, yawspeed (rad/s → deg/s)

From MAVLink `SCALED_IMU2`:
- Linear acceleration: ax, ay, az (milli-g → m/s²)
- Angular velocity: gx, gy, gz (milli-rad/s → rad/s)

Tilt angle is derived as: `tilt = sqrt(roll² + pitch²)`

### 7.3 LiDAR Data

From MAVLink `DISTANCE_SENSOR` (supports TFmini, Garmin LiDAR-Lite, etc.):
```python
dist_m = msg.current_distance / 100.0   # cm → metres
```

Direct serial (TFmini-S 9-byte protocol):
```python
if buf[0] == 0x59 and buf[1] == 0x59:
    dist_cm = buf[2] + buf[3] * 256
    dist_m  = dist_cm / 100.0
```

LiDAR altitude is used for AGL (above ground level) altitude estimation, independent of barometric altitude.

---

## 8. MAVLink Command Interface

### 8.1 Connection Topology

```
Flight Controller ──► Mission Planner (port 14550)
                  └──► This System    (port 14551)
```

Mission Planner forwards telemetry to port 14551 via its UDP output feature, allowing both systems to run simultaneously.

### 8.2 Velocity Commands

The PID outputs are sent as body-frame velocity setpoints:

```python
self.master.mav.set_position_target_local_ned_send(
    0,
    target_system, target_component,
    MAV_FRAME_BODY_OFFSET_NED,
    0b0000111111000111,   # mask: use vx, vy, vz, yaw_rate only
    0, 0, 0,              # position (ignored)
    vx, vy, vz,           # velocity m/s
    0, 0, 0,              # acceleration (ignored)
    0, yaw_rate           # yaw, yaw_rate
)
```

### 8.3 Telemetry Streams

The system requests all MAVLink data streams at startup and parses:
- `GLOBAL_POSITION_INT` — GPS lat/lon/alt, velocity
- `ATTITUDE` — roll/pitch/yaw + rates
- `SCALED_IMU2` — raw accelerometer + gyro
- `DISTANCE_SENSOR` — LiDAR rangefinder
- `SYS_STATUS` — battery voltage and percentage
- `GPS_RAW_INT` — fix type, satellite count
- `HEARTBEAT` — flight mode, armed state

---

## 9. Real-Time Performance Optimizations

| Technique | Implementation | Effect |
|-----------|---------------|--------|
| Decoupled threads | Camera, detection, display in separate threads | Display never blocked by inference |
| Zero-copy frame buffer | Latest frame stored atomically, no queue | Minimal latency |
| FP16 inference | `half=True` in YOLO call | ~2× throughput, 50% VRAM |
| GPU embedder | DeepSORT MobileNet on CUDA | Faster re-ID |
| MJPG codec | `CAP_PROP_FOURCC = MJPG` | Lower USB bandwidth, less latency |
| Buffer size = 1 | `CAP_PROP_BUFFERSIZE = 1` | No stale frames |
| Frame drop | Detection thread drops frame if busy | No queue buildup |
| Dead zone | ±8% no-command zone | Eliminates micro-oscillation |
| Optical flow fallback | LK flow when YOLO misses | Continuous lock |
| workers=0 | Single-process training | Avoids Windows paging file exhaustion |

---

## 10. HUD — Heads-Up Display

The HUD compositor overlays all system state onto the video frame each display cycle:

| Element | Description |
|---------|-------------|
| Top bar | System mode, follow state, FPS counters |
| Left panel | MAVLink telemetry (armed, mode, alt, speed, GPS, battery) |
| Right panel | Gyro (roll/pitch/yaw/rates), LiDAR distance, artificial horizon |
| Crosshair | Animated pulsing center reticle |
| Track boxes | Dim cyan boxes for all unselected tracks |
| Lock box | Pulsing gold border + green corner brackets on locked target |
| Arrow | Direction vector from frame center to target |
| Mini-map | Scaled top-down view with golden path to target |
| Velocity bars | YAW / FWD / VERT PID output visualization |
| Ping effect | Concentric ring burst on new lock acquisition |
| Spinner | Rotating arc during target reacquisition |

---

## 11. System Architecture Summary

```
drone_ai_system/
├── camera/
│   ├── video_stream.py       # MJPG capture, enhancement, zero-copy buffer
│   └── camera_selector.py    # Auto-scan + quality probe
├── detection/
│   ├── yolo_detector.py      # YOLOv8s FP16 CUDA inference
│   ├── face_detector.py      # face_recognition integration
│   ├── target_lock.py        # Lock system + optical tracker integration
│   └── target_classes.py     # VisDrone 10-class definitions + threat levels
├── tracking/
│   ├── deep_sort_tracker.py  # DeepSORT GPU embedder
│   ├── optical_tracker.py    # LK optical flow + threat assessor
│   ├── follow_engine.py      # PID follow with dead zone
│   └── pid_controller.py     # 3-axis PID (yaw, forward, vertical)
├── control/
│   └── mavlink_controller.py # MAVLink telemetry + velocity commands
├── sensors/
│   └── sensor_hub.py         # Gyro + LiDAR unified reader (50Hz)
├── utils/
│   ├── hud.py                # Full HUD compositor
│   ├── remote_lock.py        # UDP remote lock server
│   └── logger.py             # Structured logging
├── config/
│   └── settings.py           # All tunable parameters
├── train.py                  # VisDrone fine-tuning script
└── main.py                   # System entry point
```

---

## 12. Key Parameters

```python
# Detection
YOLO_MODEL           = "yolov8s.pt"   # → best.pt after training
CONFIDENCE_THRESHOLD = 0.35
DEVICE               = "cuda"
USE_FP16             = True

# Tracking
MAX_AGE              = 30    # frames before track deletion
MIN_HITS             = 3     # detections to confirm track
IOU_THRESHOLD        = 0.3

# PID
PID_KP_YAW           = 0.5,  KD = 0.10
PID_KP_FORWARD       = 0.3,  KD = 0.05
PID_KP_VERTICAL      = 0.4,  KD = 0.08
DEADZONE             = 0.08  # 8% of frame

# Camera
CAMERA_WIDTH         = 1280
CAMERA_HEIGHT        = 720
CAMERA_FPS           = 30

# MAVLink
MAVLINK_CONNECTION   = "udp:127.0.0.1:14551"
```

---

## 13. Conclusion

The implemented system fulfills all requirements of the specification:

- **Fine-tuned detection model** — YOLOv8s trained on VisDrone2019 (6,471 aerial images, 10 classes)
- **Real-time performance** — FP16 CUDA inference, decoupled threads, zero-copy frame buffer
- **Error calculation** — normalized (x, y, distance) error from bbox center vs frame center
- **3-axis PID control** — independent yaw, forward, vertical controllers with dead zone and output clamping
- **MAVLink interface** — body-frame velocity setpoints, full telemetry parsing
- **Robustness** — DeepSORT Kalman prediction + LK optical flow fallback for continuous lock
- **Sensor fusion** — Gyroscope (roll/pitch/yaw/rates) + LiDAR (AGL altitude) at 50Hz
- **Anti-drone mode** — optical flow tracking with threat assessment and intercept prediction
