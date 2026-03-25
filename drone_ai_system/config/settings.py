"""
Configuration settings for the drone AI system
"""

# Camera Settings
CAMERA_SOURCE = 1
CAMERA_WIDTH  = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS    = 30

# YOLO Detection Settings
# After training completes, swap to the trained VisDrone model:
# YOLO_MODEL = r"runs\train\visdrone_yolov8s\weights\best.pt"
YOLO_MODEL = "yolov8s.pt"   # pretrained — replace with best.pt after training
CONFIDENCE_THRESHOLD = 0.35  # lower threshold works better for small objects
IOU_THRESHOLD = 0.45
DEVICE   = "cuda"  # RTX 3050 — CUDA 12.8
USE_FP16 = True   # FP16 inference — ~2x faster, half VRAM on RTX

# Target Classes
DRONE_CLASS_ID = 0  # Adjust based on your trained model
PERSON_CLASS_ID = 0  # COCO person class

# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE = 0.6
FACE_ENCODINGS_PATH = "data/known_faces/"

# Tracking Settings
MAX_AGE = 30  # Maximum frames to keep track without detection
MIN_HITS = 3  # Minimum hits to confirm track
IOU_THRESHOLD_TRACKER = 0.3

# PID Controller Settings — anti-oscillation tuned
# Higher Kd/Kp ratio = more damping = less overshoot
PID_KP_YAW      = 0.35
PID_KD_YAW      = 0.25
PID_KP_FORWARD  = 0.20
PID_KD_FORWARD  = 0.18
PID_KP_VERTICAL = 0.28
PID_KD_VERTICAL = 0.20

# Target following settings
TARGET_CENTER_TOLERANCE = 50  # pixels
TARGET_DISTANCE_TOLERANCE = 100  # pixels

# MAVLink / Mission Planner Settings
#
# HOW TO CONNECT WITH MISSION PLANNER:
#   Option A — Mission Planner already open (recommended):
#     1. In MP: Config → Planner → check "Output this data to IP"
#        Add entry: 127.0.0.1  port 14551
#     2. Set MAVLINK_CONNECTION = "udp:127.0.0.1:14551"
#
#   Option B — Direct connection (no Mission Planner):
#     USB/serial:  MAVLINK_CONNECTION = "COM3"   (check Device Manager for port)
#     UDP direct:  MAVLINK_CONNECTION = "udp:127.0.0.1:14550"
#     TCP:         MAVLINK_CONNECTION = "tcp:127.0.0.1:5760"
#
#   Option C — SITL (software simulation):
#     MAVLINK_CONNECTION = "udp:127.0.0.1:14550"
#     TEST_MODE = False  (SITL acts as a real drone)

MAVLINK_CONNECTION = "udp:127.0.0.1:14551"   # MP UDP output port
MAVLINK_BAUD       = 57600
TAKEOFF_ALTITUDE   = 5      # meters
TEST_MODE          = True   # Set False when real drone / SITL is connected

# Swarm Settings
SWARM_ENABLED = False
SWARM_PORT = 5000
SWARM_BROADCAST_IP = "255.255.255.255"
SWARM_UPDATE_RATE = 10  # Hz
DRONE_ID = 1  # Unique ID for this drone

# Visualization Settings
DISPLAY_VIDEO = True
DISPLAY_FPS = True
DISPLAY_TRACKING_INFO = True

# Logging Settings
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = "logs/drone_system.log"
