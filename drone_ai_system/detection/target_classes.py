"""
Target class definitions — VisDrone2019 dataset (10 classes)
"""

# ── VisDrone class IDs ────────────────────────────────────────────────────────
VISDRONE_CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

# Keep COCO for fallback (yolov8n.pt pretrained)
COCO_CLASSES = {
    0:  "person",   1:  "bicycle",  2:  "car",
    3:  "motorcycle", 5: "bus",     7:  "truck",
    14: "bird",     15: "cat",      16: "dog",
}

DRONE_DATASET_CLASSES = VISDRONE_CLASSES   # alias

# ── Lockable target groups ────────────────────────────────────────────────────
TARGET_GROUPS = {
    "Person":            [0, 1],         # pedestrian + people
    "Vehicle":           [3, 4, 5, 8],   # car, van, truck, bus
    "Two-Wheeler":       [2, 6, 7, 9],   # bicycle, tricycle, awning-tricycle, motor
    "Anti-Drone":        None,           # all classes — optical tracker takes over
    "All Objects":       None,           # detect everything
}

# Threat level per class for anti-drone mode
THREAT_LEVEL = {
    0: "LOW",    # pedestrian
    1: "LOW",    # people
    2: "LOW",    # bicycle
    3: "MED",    # car
    4: "MED",    # van
    5: "HIGH",   # truck
    6: "LOW",    # tricycle
    7: "LOW",    # awning-tricycle
    8: "HIGH",   # bus
    9: "MED",    # motor
}

VISDRONE_NAME_TO_ID = {v: k for k, v in VISDRONE_CLASSES.items()}
