"""
AI-Based Autonomous Drone System
- YOLO ByteTrack (built-in, no DeepSORT overhead)
- Lightweight color-histogram ReID (persistent person IDs)
- Full HUD interface
- PID follow + MAVLink + LiDAR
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
    FACE_RECOG_ENABLED, FACE_RECOG_SKIP_FRAMES,
)
from camera.video_stream import VideoStream
from camera.camera_selector import choose_camera as _choose_camera
from detection.yolo_detector import YOLODetector
from detection.nanodet_detector import NanoDetDetector
from detection.target_lock import TargetLockSystem, choose_target_group
from tracking.pid_controller import DroneTargetFollower
from tracking.follow_engine import FollowEngine
from tracking.kalman_bbox import BBoxKalmanFilter
from tracking.reid_memory import ReIDMemory
from control.mavlink_controller import MAVLinkController
from sdk.drone_sdk import DroneSDK
from swarm.drone_node import DroneNode
from utils.logger import setup_logger
from utils.remote_lock import RemoteLockServer
from utils.hud import OptimisticHUD
from utils.recorder import Recorder
from utils.profiler import Profiler
from sensors.sensor_hub import SensorHub
from training.online_trainer import OnlineTrainer, OnlineTrainerConfig
from api.server import start_api_server
from detection.face_recognition_pipeline import FaceRecognitionPipeline


class DroneAISystem:
    def __init__(self, camera_source=None, camera_width=None, camera_height=None):
        self.logger = setup_logger("DroneAI", LOG_FILE, LOG_LEVEL)

        cam_src = camera_source if camera_source is not None else CAMERA_SOURCE
        cam_w   = camera_width  if camera_width  is not None else CAMERA_WIDTH
        cam_h   = camera_height if camera_height is not None else CAMERA_HEIGHT

        self.video_stream = VideoStream(cam_src, cam_w, cam_h, CAMERA_FPS)

        if DETECTOR_BACKEND == "nanodet":
            self.detector = NanoDetDetector(NANODET_MODEL, CONFIDENCE_THRESHOLD, DEVICE)
        else:
            self.detector = YOLODetector(YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE)

        # Lightweight ReID — color histogram, ~0.3ms per frame
        self._reid = ReIDMemory(similarity_threshold=0.75, max_age_seconds=120.0)

        self.target_follower = DroneTargetFollower(
            PID_KP_YAW, PID_KD_YAW,
            PID_KP_FORWARD, PID_KD_FORWARD,
            PID_KP_VERTICAL, PID_KD_VERTICAL,
        )
        self.follow_engine = FollowEngine(
            PID_KP_YAW, PID_KD_YAW,
            PID_KP_FORWARD, PID_KD_FORWARD,
            PID_KP_VERTICAL, PID_KD_VERTICAL,
        )
        self.mavlink         = None
        self.mavlink_enabled = False
        self._sdk            = None    # universal SDK instance
        self.swarm_node      = DroneNode(DRONE_ID, SWARM_PORT, SWARM_BROADCAST_IP) if SWARM_ENABLED else None
        self.target_track_id = None
        self.running         = False

        self._lock_system    = TargetLockSystem()
        self._remote         = RemoteLockServer(port=9000, on_command=self._on_remote_cmd)
        self._sensor_hub     = SensorHub(mavlink_ctrl=None, test_mode=TEST_MODE)
        self._recorder       = Recorder(cam_w, cam_h, CAMERA_FPS)
        self._profiler       = Profiler()

        # Online trainer — OFF by default, press O to enable
        self._online_trainer = OnlineTrainer(
            self.detector,
            OnlineTrainerConfig(
                min_confidence    = 0.65,
                collect_every_n   = 10,
                train_every_n     = 300,
                min_samples_start = 50,
                epochs            = 3,
                batch             = 4,
                device            = "cpu",
                data_dir          = "online_data",
                model_path        = YOLO_MODEL,
            )
        )
        self._online_learning = False   # OFF until user presses O
        self._kalman         = BBoxKalmanFilter(process_noise=1e-2, measurement_noise=5e-2)
        self._hud            = OptimisticHUD(cam_w, cam_h)
        self._cam_w          = cam_w
        self._cam_h          = cam_h
        self._prev_locked_id = None

        import socket as _s
        try:
            self._remote_ip = _s.gethostbyname(_s.gethostname())
        except Exception:
            self._remote_ip = "127.0.0.1"

        self._lock            = threading.Lock()
        self._detect_frame    = None
        self._last_detections = []
        self._last_tracks     = []

        # ── Face Recognition Pipeline ─────────────────────────────────────────
        self._face_pipeline = FaceRecognitionPipeline(
            db_path = FACE_ENCODINGS_PATH.rstrip("/\\") + "/face_db.npz",
            device  = DEVICE,
            enabled = FACE_RECOG_ENABLED,
        )

    def start(self):
        self.video_stream.start()
        if self.swarm_node:
            self.swarm_node.start()
        self._remote.start()
        self._remote.register_system(self)   # wire telemetry into UDP server
        self._sensor_hub.start()
        # Start REST API server (background thread)
        start_api_server(self, host="0.0.0.0", port=8000)
        self.running = True
        threading.Thread(target=self._detection_worker, daemon=True).start()
        self.logger.info("System started")

    def _on_remote_cmd(self, cmd: dict, addr):
        action = cmd.get("cmd")
        if action == "lock":
            tid = cmd.get("track_id")
            if tid is not None:
                self._lock_system.lock(int(tid))
        elif action == "unlock":
            self._lock_system.unlock()
        elif action == "group":
            self._lock_system.select_target_group(cmd.get("group", "Person"))
        elif action == "follow":
            enabled = cmd.get("enabled", True)
            if enabled != self.follow_engine.enabled:
                self.follow_engine.toggle()

    def connect_mavlink(self):
        """Connect via MAVLink (backward compat) — uses DroneSDK internally."""
        try:
            self._sdk = DroneSDK("mavlink", connection=MAVLINK_CONNECTION,
                                 baud=MAVLINK_BAUD)
            if self._sdk.connect():
                self.mavlink_enabled = True
                self._sensor_hub._mav = self._sdk._backend  # feed into sensor hub
                self.logger.info("DroneSDK/MAVLink connected")
            else:
                self.logger.warning("MAVLink not found — vision-only mode")
        except Exception as e:
            self.logger.error(f"SDK error: {e}")

    def connect_sdk(self, backend: str, connection: str = "", baud: int = 57600):
        """Connect any drone backend via universal SDK."""
        try:
            self._sdk = DroneSDK(backend, connection=connection, baud=baud)
            if self._sdk.connect():
                self.mavlink_enabled = True
                self.logger.info(f"DroneSDK/{backend} connected")
            else:
                self.logger.warning(f"SDK/{backend} not found — vision-only mode")
        except Exception as e:
            self.logger.error(f"SDK error: {e}")

    def _detection_worker(self):
        """
        Background thread:
          YOLO ByteTrack (built-in, fast) → ReID memory (color histogram)
        No DeepSORT, no MobileNet embedder — eliminates the main lag source.
        """
        while self.running:
            with self._lock:
                frame = self._detect_frame
                self._detect_frame = None
            if frame is None:
                time.sleep(0.005)
                continue
            try:
                with self._profiler.measure("detect+track"):
                    # YOLO track() uses ByteTrack internally — single GPU call
                    raw_tracks = self.detector.track(frame)
                    # Inject class name into each track from YOLO model names
                    model_names = getattr(self.detector.model, 'names', {})
                    for t in raw_tracks:
                        t['class_name'] = model_names.get(t['class'], f"cls{t['class']}")
                    # Filter by target class group
                    class_ids = self._lock_system.locked_class_ids
                    if class_ids is not None:
                        raw_tracks = [t for t in raw_tracks if t['class'] in class_ids]
                    # Apply ReID — remap to persistent IDs (~0.3ms)
                    tracks = self._reid.update(raw_tracks, frame)
                    # ── Face Recognition (person-only, frame-skipped) ─────────
                    # Runs only on person tracks, every N frames, non-blocking.
                    # Injects: identity, face_conf, face_label into each track.
                    tracks = self._face_pipeline.process(frame, tracks)
                    # Build detections tuple list for filter_detections compatibility
                    detections = [(t['bbox'][0], t['bbox'][1], t['bbox'][2], t['bbox'][3],
                                   t['conf'], t['class']) for t in tracks]
                with self._lock:
                    self._last_detections = detections
                    self._last_tracks     = tracks
                # Feed to online trainer only if enabled
                if self._online_learning:
                    self._online_trainer.collect(frame, detections)
            except Exception as e:
                self.logger.error(f"Detection error: {e}")

    def run(self):
        self.logger.info("Main loop — Q=quit R=unlock F=follow V=record P=profiler")

        click_pos   = [None]
        window_size = [self._cam_w, self._cam_h]   # updated each frame

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                # Scale click from screen coords → camera coords
                sw, sh = window_size
                if sw > 0 and sh > 0:
                    cx = int(x * self._cam_w / sw)
                    cy = int(y * self._cam_h / sh)
                else:
                    cx, cy = x, y
                click_pos[0] = (cx, cy)

        cv2.namedWindow("Drone AI System", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Drone AI System", cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback("Drone AI System", on_mouse)

        _fps_counter = 0
        _fps_t       = time.time()
        _display_fps = 0.0

        while self.running:
            ret, frame = self.video_stream.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Single copy — shared between detection queue and display
            frame = frame.copy()

            with self._lock:
                self._detect_frame = frame   # no extra copy
                detections = list(self._last_detections)
                tracks     = list(self._last_tracks)

            # Click-to-lock (manual target selection)
            if click_pos[0] is not None:
                cx_c, cy_c = click_pos[0]
                click_pos[0] = None
                self._lock_system.click_lock(tracks, cx_c, cy_c)

            # Auto-lock only if nothing is locked AND no manual click pending
            prev_id  = self._prev_locked_id
            filtered = self._lock_system.filter_detections(detections)
            if (not self._lock_system.validate(tracks)
                    and filtered
                    and self._lock_system.locked_track_id is None):
                tid = self._lock_system.auto_lock(tracks, self._cam_w, self._cam_h)
                if tid:
                    self._lock_system.lock(tid)

            self.target_track_id = self._lock_system.locked_track_id
            locked_track = self._lock_system.get_locked_track(tracks)

            # Kalman smooth locked bbox
            if locked_track is not None:
                smoothed = self._kalman.update(locked_track['bbox'])
                locked_track = dict(locked_track, bbox=smoothed)
            else:
                pred = self._kalman.predict()
                if pred and self._lock_system.anti_drone:
                    locked_track = {'track_id': self.target_track_id,
                                    'bbox': pred, 'class': None, 'conf': 0.0}
                else:
                    self._kalman.reset()

            # HUD events
            cur_id = self.target_track_id
            if cur_id != prev_id:
                if cur_id is not None and locked_track is not None:
                    x1, y1, x2, y2 = locked_track['bbox']
                    self._hud.on_lock(((x1+x2)//2, (y1+y2)//2))
                elif prev_id is not None:
                    self._hud.on_lost((self._cam_w//2, self._cam_h//2))
            elif cur_id is not None and prev_id is None and locked_track is not None:
                self._hud.on_reacquired()
            self._prev_locked_id = cur_id

            # PID + MAVLink
            velocities  = (0.0, 0.0, 0.0)
            sensor_snap = self._sensor_hub.get().to_dict()
            if self.target_track_id is not None:
                if locked_track:
                    with self._profiler.measure("pid"):
                        velocities = self.follow_engine.update(
                            locked_track, self._cam_w, self._cam_h,
                            sensor_data=sensor_snap)
                    yaw, fwd, vert = velocities
                    if self.mavlink_enabled and self._sdk:
                        self._sdk.send_velocity(fwd, 0, -vert, yaw)
                    if self.swarm_node:
                        self.swarm_node.update_state(target=locked_track)
                else:
                    self.follow_engine.update(None, self._cam_w, self._cam_h)
                    self._lock_system.unlock()
                    self.target_follower.reset()
            else:
                self.follow_engine.update(None, self._cam_w, self._cam_h)

            # Display
            if DISPLAY_VIDEO:
                cam_fps = self.video_stream.get_capture_fps()
                _fps_counter += 1
                now = time.time()
                if now - _fps_t >= 1.0:
                    _display_fps = _fps_counter / (now - _fps_t)
                    _fps_counter = 0
                    _fps_t       = now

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
                        telemetry=self._sdk.get_telemetry() if self.mavlink_enabled and self._sdk else None,
                        sensor_data=sensor_snap if self.mavlink_enabled else None,
                    )
                frame = self._profiler.draw(frame)

                # Direction label
                cv2.putText(frame, f"DIR: {self.follow_engine.direction}",
                            (frame.shape[1]//2 - 55, frame.shape[0] - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

                # Online trainer status badge
                ot = self._online_trainer.get_status()
                if not self._online_learning:
                    ot_txt = "ONLINE LEARN: OFF  [O to enable]"
                    ot_col = (80, 90, 100)
                elif ot["training"]:
                    ot_txt = f"TRAINING...  data:{ot['collected']}"
                    ot_col = (0, 165, 255)
                else:
                    ot_txt = f"ONLINE LEARN: ON  data:{ot['collected']}  runs:{ot['trained_runs']}  next:{ot['next_train_in']}"
                    ot_col = (71, 255, 105)
                cv2.putText(frame, ot_txt, (10, frame.shape[0] - 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, ot_col, 1)

                # Face recognition status badge
                fr_ids = self._face_pipeline.list_identities()
                if not self._face_pipeline.enabled:
                    fr_txt = "FACE RECOG: OFF  [I to enable]"
                    fr_col = (80, 90, 100)
                elif not fr_ids:
                    fr_txt = "FACE RECOG: ON  (no faces enrolled)"
                    fr_col = (0, 215, 255)
                else:
                    fr_txt = f"FACE RECOG: ON  identities:{len(fr_ids)}  [{', '.join(fr_ids[:3])}{'...' if len(fr_ids)>3 else ''}]"
                    fr_col = (71, 255, 105)
                cv2.putText(frame, fr_txt, (10, frame.shape[0] - 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, fr_col, 1)

                if self._recorder.recording:
                    self._recorder.write(frame, tracks, locked_track,
                                         velocities, sensor_snap)

                rect = cv2.getWindowImageRect("Drone AI System")
                sw, sh = rect[2], rect[3]
                if sw > 0 and sh > 0:
                    window_size[0] = sw
                    window_size[1] = sh
                    frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
                cv2.imshow("Drone AI System", frame)

            if self.swarm_node:
                self.swarm_node.broadcast_state()

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t') and self.mavlink_enabled and self._sdk:
                self._sdk.takeoff(TAKEOFF_ALTITUDE)
            elif key == ord('l') and self.mavlink_enabled and self._sdk:
                self._sdk.land()
            elif key == ord('h') and self.mavlink_enabled and self._sdk:
                self._sdk.return_to_launch()
            elif key == ord('g') and self.mavlink_enabled and self._sdk:
                self._sdk.set_mode("GUIDED")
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
            elif key == ord('o'):
                self._online_learning = not self._online_learning
                if self._online_learning:
                    self._online_trainer.start()
                    print("[OnlineLearning] ENABLED — collecting live data")
                else:
                    self._online_trainer.stop()
                    print("[OnlineLearning] DISABLED — using original model")
            elif key == ord('i'):
                self._face_pipeline.toggle()

    def stop(self):
        self.running = False
        self.video_stream.stop()
        self._remote.stop()
        self._sensor_hub.stop()
        self._online_trainer.stop()
        self._face_pipeline.stop()
        if self._recorder.recording:
            self._recorder.stop()
        if self.swarm_node:
            self.swarm_node.stop()
        if self._sdk:
            self._sdk.disconnect()
        cv2.destroyAllWindows()
        self.logger.info("System stopped")


def main():
    print("=" * 52)
    print("  AI-Based Autonomous Drone System")
    print(f"  MODE : {'TEST' if TEST_MODE else 'LIVE'}")
    print("  Q=Quit  R=Unlock  F=Follow  V=Record  P=Profile")
    print("=" * 52)

    camera_source, cam_w, cam_h = _choose_camera()
    target_group = choose_target_group()
    system = DroneAISystem(camera_source=camera_source,
                           camera_width=cam_w, camera_height=cam_h)
    system._lock_system.select_target_group(target_group)

    print("\n+------------------------------------------+")
    print("|  LiDAR: 1=connected  2=no LiDAR (default)|")
    print("+------------------------------------------+")
    lidar_choice = input("Enter [1-2] (default=2): ").strip()
    system.follow_engine.lidar_enabled = (lidar_choice == "1") or LIDAR_ENABLED
    print(f"  LiDAR: {'ON' if system.follow_engine.lidar_enabled else 'OFF'}\n")

    try:
        system.start()
        if TEST_MODE:
            print("[TEST MODE] MAVLink skipped\n")
        else:
            print("\n+------------------------------------------+")
            print("|  DRONE BACKEND                           |")
            print("|  1. MAVLink  (ArduCopter/Mission Planner)|")
            print("|  2. AirSim   (simulator)                 |")
            print("|  3. DJI      (UDP bridge)                |")
            print("|  4. Sim      (software only)             |")
            print("|  5. Skip     (vision only)               |")
            print("+------------------------------------------+")
            bc = input("Choose backend [1-5] (default=5): ").strip()
            if bc == "1":
                system.connect_mavlink()
            elif bc == "2":
                system.connect_sdk("airsim")
            elif bc == "3":
                host = input("  DJI bridge IP:port (default 192.168.1.100:8889): ").strip()
                system.connect_sdk("dji", connection=host or "192.168.1.100:8889")
            elif bc == "4":
                system.connect_sdk("sim")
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
