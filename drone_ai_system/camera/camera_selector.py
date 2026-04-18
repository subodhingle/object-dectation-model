"""
Camera selector — scans IDs 0-9, reports resolution, quality score.
Returns (source, width, height) so VideoStream uses the right profile.
"""
import cv2
import numpy as np
from typing import Optional, Tuple


def probe_camera(cam_id: int) -> Optional[Tuple[int, int, int, float, float]]:
    """
    Open camera at 1280x720, grab a few frames, measure sharpness + brightness.
    Returns (cam_id, width, height, sharpness, brightness) or None if unavailable.
    """
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None

    # Try MJPG, fall back to default if no frames come through
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    # Quick check — if MJPG gives nothing, reopen without it
    ret, _ = cap.read()
    if not ret:
        cap.release()
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    frames = []
    for _ in range(8):
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not frames:
        return None

    gray       = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY)
    sharpness  = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = float(np.mean(gray))
    return (cam_id, w, h, sharpness, brightness)


def choose_camera() -> Tuple[int, int, int]:
    """
    Scan IDs 0-9, display a quality-annotated menu, return (source, width, height).
    """
    print("\n  Scanning cameras (0-9)...")
    available = []

    for i in range(10):
        print(f"  ID {i} ...", end=" ", flush=True)
        result = probe_camera(i)
        if result:
            cam_id, w, h, sharp, bright = result
            quality = "good" if sharp > 80 else ("ok" if sharp > 30 else "blurry")
            available.append((cam_id, w, h, sharp, bright, quality))
            print(f"FOUND [{w}x{h}]  sharpness:{sharp:.0f}  brightness:{bright:.0f}  [{quality}]")
        else:
            print("not available")

    available.append(("url", 1280, 720, 0, 0, ""))   # manual URL option

    print("\n┌────────────────────────────────────────────────────────┐")
    print("│              SELECT CAMERA SOURCE                      │")
    print("├────────────────────────────────────────────────────────┤")
    for idx, entry in enumerate(available, 1):
        src, w, h, sharp, bright, quality = entry
        if src == "url":
            print(f"│  {idx}. ESP32-CAM / RTSP URL")
        else:
            bar = "█" * min(int(sharp / 20), 10)
            print(f"│  {idx}. Camera ID {src}  ({w}x{h})  quality:[{bar:<10}] {quality}")
    print("└────────────────────────────────────────────────────────┘")

    choice = input(f"\nEnter choice [1-{len(available)}] (default=1): ").strip()
    try:
        idx = max(0, min(int(choice) - 1, len(available) - 1))
    except ValueError:
        idx = 0

    src, w, h, *_ = available[idx]
    if src == "url":
        print("  Enter full URL, e.g.:")
        print("    rtsp://192.168.1.100/stream")
        print("    http://192.168.1.100:81/stream")
        src = input("  URL: ").strip()
        w, h = 1280, 720
    print(f"  → Camera {src} selected  ({w}x{h})\n")
    return src, w, h
