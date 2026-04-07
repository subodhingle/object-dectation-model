"""
Main control program — AI-based autonomous drone system
Lag-free: camera display runs at full FPS, YOLO runs in background thread
"""
import cv2
import time
import threading
import numpy as np

from config.settings import (
    CAMERA_SOURCE, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    YOLO_MODEL, NANODET_MODEL, CONFIDENCE_THRESHOLD, DEVICE,
    DETECTOR_BACKEND,
    FACE_ENCODINGS_PATH, FACE_RECOGNITION_TOLERANCE,
    MAX_AGE, MIN_HITS, IOU_THRESHOLD_TRACKER,
    PID_KP_YAW, PID_KD_YAW, PID_KP_FORWARD, PID_KD_FORWARD,
    PID_KP_VERTICAL, PID_KD_VERTICAL,
    MAVLINK_CONNECTION, MAVLINK_BAUD, TAKEOFF_ALTITUDE,
    SWARM_ENABLED, SWARM_PORT, SWARM_BROADCAST_IP, DRONE_ID,
    DISPLAY_VIDEO, DISPLAY_FPS,
    LOG_LEVEL, LOG_FILE,
    TEST_MODE, LIDAR_ENABLED,
)
from camera.video_stream import VideoStream
from camera.camera_selector import choose_camera as _choose_camera
from detection.yolo_detector import YOLODetector
from detection.nanodet_detector import NanoDetDetector
from detection.face_detector import FaceDetector
from detection.target_lock import TargetLockSystem, choose_target_group
from tracking.deep_sort_tracker import MultiTargetTracker
from tracking.pid_controller import DroneTargetFollower
from tracking.follow_engine import FollowEngine
from tracking.kalman_bbox import BBoxKalmanFilter
from control.mavlink_controller import MAVLinkController
from swarm.drone_node import DroneNode
from utils.logger import setup_logger
from utils.remote_lock import RemoteLockServer
from utils.hud import OptimisticHUD
from utils.recorder import Recorder
from utils.profiler import Profiler
from sensors.sensor_hub import SensorHub


class DroneAISystem:
    def __init__(self, camera_source=None, camera_width=None, camera_height=None):
        self.logger = setup_logger("DroneAI", LOG_FILE, LOG_LEVEL)
        self.logger.info("Initializing Drone AI System")

        cam_src = camera_source if camera_source is not None else CAMERA_SOURCE
        cam_w   = camera_width  if camera_width  is not None else CAMERA_WIDTH
        cam_h   = camera_height if camera_height is not None else CAMERA_HEIGHT
        self.logger.info(f"Camera source: {cam_src}  {cam_w}x{cam_h}")

        self.video_stream    = VideoStream(cam_src, cam_w, cam_h, CAMERA_FPS)
        # Detector — NanoDet or YOLO based on settings
        if DETECTOR_BACKEND == "nanodet":
            self.detector = NanoDetDetector(NANODET_MODEL, CONFIDENCE_THRESHOLD, DEVICE)
        else:
            self.detector = YOLODetector(YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE)
        self.logger.info(f"Detector: {DETECTOR_BACKEND}")
        self.face_detector   = FaceDetector(FACE_ENCODINGS_PATH, FACE_RECOGNITION_TOLERANCE)
        self.tracker         = MultiTargetTracker(MAX_AGE, MIN_HITS, IOU_THRESHOLD_TRACKER)
        self.target_follower = DroneTargetFollower(
            PID_KP_YAW, PID_KD_YAW,
            PID_KP_FORWARD, PID_KD_FORWARD,
            PID_KP_VERTICAL, PID_KD_VERTICAL,
        )
        self.follow_engine   = FollowEngine(
            PID_KP_YAW, PID_KD_YAW,
            PID_KP_FORWARD, PID_KD_FORWARD,
            PID_KP_VERTICAL, PID_KD_VERTICAL,
        )
        self.mavlink         = None
        self.mavlink_enabled = False
        self.swarm_node      = DroneNode(DRONE_ID, SWARM_PORT, SWARM_BROADCAST_IP) if SWARM_ENABLED else None
        self.target_track_id = None
        self.running         = False

        # Target lock system
        self._lock_system = TargetLockSystem()

        # Remote lock server (UDP port 9000)
        self._remote = RemoteLockServer(port=9000, on_command=self._on_remote_cmd)

        # Sensor hub — gyro + lidar (simulated in TEST_MODE, MAVLink when connected)
        self._sensor_hub = SensorHub(mavlink_ctrl=None, test_mode=TEST_MODE)

        # Recorder — press V to start/stop
        self._recorder = Recorder(cam_w, cam_h, CAMERA_FPS)

        # Profiler — per-component timing overlay
        self._profiler = Profiler()

        # Kalman filter for locked target bbox smoothing
        self._kalman = BBoxKalmanFilter(process_noise=1e-2, measurement_noise=5e-2)

        # HUD
        self._hud     = OptimisticHUD(cam_w, cam_h)
        self._cam_w   = cam_w
        self._cam_h   = cam_h
        self._prev_locked_id = None

        # Remote IP cache
        import socket as _s
        try:
            self._remote_ip = _s.gethostbyname(_s.gethostname())
        except Exception:
            self._remote_ip = "127.0.0.1"

        # Thread-safe detection state
        self._lock            = threading.Lock()
        self._detect_frame    = None
        self._last_detections = []
        self._last_tracks     = []
        self._last_faces      = []

    def start(self):
        self.video_stream.start()
        if self.swarm_node:
            self.swarm_node.start()
        self._remote.start()
        self._sensor_hub.start()
        self.running = True
        threading.Thread(target=self._detection_worker, daemon=True).start()
        self.logger.info("System started")

    def _on_remote_cmd(self, cmd: dict, addr):
        """Handle incoming remote lock commands"""
        action = cmd.get("cmd")
        if action == "lock":
            tid = cmd.get("track_id")
            if tid is not None:
                self._lock_system.lock(int(tid))
                self.logger.info(f"[Remote] Lock → track {tid} from {addr[0]}")
        elif action == "unlock":
            self._lock_system.unlock()
            self.logger.info(f"[Remote] Unlock from {addr[0]}")
        elif action == "group":
            group = cmd.get("group", "Person")
            self._lock_system.select_target_group(group)
            self.logger.info(f"[Remote] Group → {group} from {addr[0]}")
        elif action == "follow":
            enabled = cmd.get("enabled", True)
            if enabled != self.follow_engine.enabled:
                self.follow_engine.toggle()
            self.logger.info(f"[Remote] Follow → {enabled} from {addr[0]}")
        elif action == "status":
            self.logger.info(f"[Remote] Status request from {addr[0]}")

    def connect_mavlink(self):
        try:
            self.mavlink = MAVLinkController(MAVLINK_CONNECTION, MAVLINK_BAUD)
            if self.mavlink.connect():
                self.mavlink_enabled = True
                self._sensor_hub._mav = self.mavlink   # feed MAVLink into sensor hub
                self.logger.info("MAVLink connected")
            else:
                self.logger.warning("MAVLink not found — vision-only mode")
        except Exception as e:
            self.logger.error(f"MAVLink error: {e}")

    def _detection_worker(self):
        """Background thread: YOLO + tracking + face — never blocks camera"""
        while self.running:
            with self._lock:
                frame = self._detect_frame
                self._detect_frame = None
            if frame is None:
                time.sleep(0.005)
                continue
            try:
                with self._profiler.measure("detection"):
                    detections = self.detector.detect(frame)
                with self._profiler.measure("tracking"):
                    tracks     = self.tracker.update(detections, frame)
                faces = []
                with self._lock:
                    self._last_detections = detections
                    self._last_tracks     = tracks
                    self._last_faces      = faces
            except Exception as e:
                self.logger.error(f"Detection error: {e}")

    def run(self):
        self.logger.info("Main loop started — press Q to quit")

        # Mouse click-to-lock callback
        click_pos = [None]
        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                click_pos[0] = (x, y)

        # Fullscreen window
        cv2.namedWindow("Drone AI System", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Drone AI System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback("Drone AI System", on_mouse)

        # Display FPS tracking
        _disp_fps_counter = 0
        _disp_fps_t       = time.time()
        _display_fps      = 0.0

        while self.running:
            ret, frame = self.video_stream.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame = frame.copy()

            # Send to background detection (drop if busy)
            with self._lock:
                self._detect_frame = frame.copy()
                detections = list(self._last_detections)
                tracks     = list(self._last_tracks)

            # Filter detections by locked target group
            filtered = self._lock_system.filter_detections(detections)

            # Handle click-to-lock
            if click_pos[0] is not None:
                cx_click, cy_click = click_pos[0]
                click_pos[0] = None
                self._lock_system.click_lock(tracks, cx_click, cy_click)

            # Auto-lock if nothing locked yet
            prev_id = self._prev_locked_id
            if not self._lock_system.validate(tracks) and filtered:
                tid = self._lock_system.auto_lock(tracks, self._cam_w, self._cam_h)
                if tid:
                    self._lock_system.lock(tid)
                    self.logger.info(f"Auto-locked target ID: {tid}")

            self.target_track_id = self._lock_system.locked_track_id
            locked_track = self._lock_system.get_locked_track(tracks)

            # ── Kalman smooth locked bbox ─────────────────────────────────────
            if locked_track is not None:
                smoothed_bbox = self._kalman.update(locked_track['bbox'])
                locked_track  = dict(locked_track, bbox=smoothed_bbox)
            else:
                predicted = self._kalman.predict()
                if predicted and self._lock_system.anti_drone:
                    # Use Kalman prediction when YOLO loses target briefly
                    locked_track = {'track_id': self.target_track_id,
                                    'bbox': predicted, 'class': None}
                else:
                    self._kalman.reset()

            # ── HUD event triggers ────────────────────────────────────────────
            cur_id = self.target_track_id
            if cur_id != prev_id:
                if cur_id is not None and locked_track is not None:
                    # New lock acquired
                    x1, y1, x2, y2 = locked_track['bbox']
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    self._hud.on_lock(center)
                elif prev_id is not None:
                    # Lock lost — use frame center as spinner position
                    self._hud.on_lost((self._cam_w // 2, self._cam_h // 2))
            elif cur_id is not None and locked_track is None:
                # Still lost
                pass
            elif cur_id is not None and prev_id is None and locked_track is not None:
                self._hud.on_reacquired()
            self._prev_locked_id = cur_id

            # ── PID follow ────────────────────────────────────────────────────
            velocities = (0.0, 0.0, 0.0)
            if self.target_track_id is not None:
                if locked_track:
                    with self._profiler.measure("pid"):
                        velocities = self.follow_engine.update(
                            locked_track, self._cam_w, self._cam_h,
                            sensor_data=self._sensor_hub.get().to_dict()
                        )
                    yaw, fwd, vert = velocities
                    if self.mavlink_enabled:
                        self.mavlink.send_velocity_command(fwd, 0, -vert, yaw)
                    if self.swarm_node:
                        self.swarm_node.update_state(target=locked_track)
                else:
                    self.follow_engine.update(None, self._cam_w, self._cam_h)
                    self._lock_system.unlock()
                    self.target_follower.reset()
            else:
                self.follow_engine.update(None, self._cam_w, self._cam_h)

            # ── Display ───────────────────────────────────────────────────────
            if DISPLAY_VIDEO:
                cam_fps = self.video_stream.get_capture_fps()

                # Update display FPS counter
                _disp_fps_counter += 1
                now = time.time()
                if now - _disp_fps_t >= 1.0:
                    _display_fps      = _disp_fps_counter / (now - _disp_fps_t)
                    _disp_fps_counter = 0
                    _disp_fps_t       = now

                with self._profiler.measure("hud"):
                    frame = self._hud.draw(
                        frame,
                        tracks=tracks,
                        locked_track=locked_track,
                        follow_enabled=self.follow_engine.enabled,
                        velocities=velocities,
                        cam_fps=cam_fps,
                        display_fps=_display_fps,
                        test_mode=TEST_MODE,
                        remote_ip=self._remote_ip,
                        telemetry=self.mavlink.get_telemetry() if self.mavlink_enabled else None,
                        sensor_data=self._sensor_hub.get().to_dict(),
                    )

                # Profiler overlay
                frame = self._profiler.draw(frame)

                # Recorder
                if self._recorder.recording:
                    self._recorder.write(frame, tracks, locked_track,
                                         velocities, self._sensor_hub.get().to_dict())

                # Scale to fullscreen resolution
                rect = cv2.getWindowImageRect("Drone AI System")
                sw, sh = rect[2], rect[3]
                if sw > 0 and sh > 0:
                    frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
                cv2.imshow("Drone AI System", frame)

            if self.swarm_node:
                self.swarm_node.broadcast_state()

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t') and self.mavlink_enabled:
                self.mavlink.takeoff(TAKEOFF_ALTITUDE)
            elif key == ord('l') and self.mavlink_enabled:
                self.mavlink.land()
            elif key == ord('h') and self.mavlink_enabled:
                self.mavlink.return_to_launch()
            elif key == ord('g') and self.mavlink_enabled:
                self.mavlink.ensure_guided()
            elif key == ord('r'):
                self._lock_system.unlock()
                self.target_follower.reset()
                self._kalman.reset()
                self.logger.info("Target unlocked")
            elif key == ord('f'):
                self.follow_engine.toggle()
            elif key == ord('v'):
                if self._recorder.recording:
                    self._recorder.stop()
                else:
                    self._recorder.start()
            elif key == ord('p'):
                self._profiler.enabled = not self._profiler.enabled

    def stop(self):
        self.running = False
        self.video_stream.stop()
        self._remote.stop()
        self._sensor_hub.stop()
        if self._recorder.recording:
            self._recorder.stop()
        if self.swarm_node:
            self.swarm_node.stop()
        if self.mavlink:
            self.mavlink.disconnect()
        cv2.destroyAllWindows()
        self.logger.info("System stopped")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 52)
    print("  AI-Based Autonomous Drone System")
    print(f"  MODE : {'TEST (no MAVLink)' if TEST_MODE else 'LIVE (drone + MAVLink)'}")
    print("  Keys : Q=Quit  T=Takeoff  L=Land  G=Guided  H=RTL  R=Unlock  F=Follow toggle")
    print("=" * 52)

    camera_source, cam_w, cam_h = _choose_camera()
    target_group  = choose_target_group()
    system = DroneAISystem(camera_source=camera_source,
                           camera_width=cam_w,
                           camera_height=cam_h)
    system._lock_system.select_target_group(target_group)

    # ── LiDAR choice ──────────────────────────────────────────────────────────
    print("\n┌──────────────────────────────────────────┐")
    print("│         LIDAR DISTANCE SENSOR            │")
    print("├──────────────────────────────────────────┤")
    print("│  1. LiDAR connected  (MAVLink/serial)    │")
    print("│  2. No LiDAR         (bbox area proxy)   │")
    print("└──────────────────────────────────────────┘")
    lidar_choice = input("\nEnter choice [1-2] (default=2): ").strip()
    use_lidar = (lidar_choice == "1") or LIDAR_ENABLED
    system.follow_engine.lidar_enabled = use_lidar
    if use_lidar:
        print("  → LiDAR ON — forward PID uses validated distance\n")
    else:
        print("  → LiDAR OFF — forward PID uses bbox area estimate\n")

    try:
        system.start()
        if TEST_MODE:
            print("[TEST MODE] MAVLink skipped\n")
        else:
            if input("Connect to flight controller? (y/n): ").strip().lower() == 'y':
                system.connect_mavlink()
        system.run()
    except KeyboardInterrupt:
        print("\nStopped by user")
    except Exception as e:
        import traceback
        print(f"\nError: {e}")
        traceback.print_exc()
    finally:
        system.stop()


if __name__ == "__main__":
    main()
