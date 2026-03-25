"""
Sensor Hub — Gyroscope + LiDAR integration.

Gyro  : reads roll/pitch/yaw from MAVLink ATTITUDE messages (already in
        mavlink_controller.py telemetry) OR from a serial IMU (MPU6050/ICM42688).
LiDAR : reads distance from MAVLink DISTANCE_SENSOR messages OR serial
        (TFmini / TFmini-S / Benewake / Garmin LiDAR-Lite).

Both sources are unified into a single SensorData dict that the rest of
the system consumes — so swapping hardware only requires changing the
source config, not the rest of the code.

Usage:
    hub = SensorHub(mavlink_controller)   # MAVLink source
    hub.start()
    data = hub.get()   # always returns latest snapshot
    hub.stop()
"""
import threading
import time
import math
from typing import Optional, Dict
from dataclasses import dataclass, field


@dataclass
class SensorData:
    # ── Gyro / IMU ────────────────────────────────────────────────────────────
    roll:        float = 0.0    # degrees, + = right wing down
    pitch:       float = 0.0    # degrees, + = nose up
    yaw:         float = 0.0    # degrees, 0-360 heading
    roll_rate:   float = 0.0    # deg/s
    pitch_rate:  float = 0.0    # deg/s
    yaw_rate:    float = 0.0    # deg/s
    accel_x:     float = 0.0    # m/s²
    accel_y:     float = 0.0    # m/s²
    accel_z:     float = 0.0    # m/s²
    gyro_ok:     bool  = False

    # ── LiDAR ─────────────────────────────────────────────────────────────────
    lidar_dist:  float = -1.0   # metres, -1 = no reading
    lidar_min:   float = 0.2    # sensor minimum range
    lidar_max:   float = 40.0   # sensor maximum range
    lidar_ok:    bool  = False

    # ── Derived ───────────────────────────────────────────────────────────────
    altitude_lidar: float = -1.0   # AGL altitude from lidar (m)
    tilt_angle:     float = 0.0    # total tilt = sqrt(roll²+pitch²)
    timestamp:      float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "roll": self.roll, "pitch": self.pitch, "yaw": self.yaw,
            "roll_rate": self.roll_rate, "pitch_rate": self.pitch_rate,
            "yaw_rate": self.yaw_rate,
            "accel_x": self.accel_x, "accel_y": self.accel_y, "accel_z": self.accel_z,
            "gyro_ok": self.gyro_ok,
            "lidar_dist": self.lidar_dist, "lidar_ok": self.lidar_ok,
            "altitude_lidar": self.altitude_lidar,
            "tilt_angle": self.tilt_angle,
        }


class SensorHub:
    """
    Unified sensor reader.
    Source priority: MAVLink > Serial IMU > Simulated (test mode).
    """
    def __init__(self, mavlink_ctrl=None, serial_port: str = None,
                 serial_baud: int = 115200, test_mode: bool = False):
        self._mav        = mavlink_ctrl   # MAVLinkController instance or None
        self._serial_port = serial_port
        self._serial_baud = serial_baud
        self._test_mode  = test_mode

        self._data       = SensorData()
        self._lock       = threading.Lock()
        self._running    = False
        self._thread     = None

        # Serial handles (opened lazily)
        self._ser_imu    = None
        self._ser_lidar  = None

        # For rate estimation
        self._prev_roll  = 0.0
        self._prev_pitch = 0.0
        self._prev_yaw   = 0.0
        self._prev_t     = time.time()

    # ── Start / stop ──────────────────────────────────────────────────────────
    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name="SensorHub")
        self._thread.start()
        print(f"[SensorHub] Started — source: "
              f"{'MAVLink' if self._mav else 'Serial' if self._serial_port else 'Simulated'}")

    def stop(self):
        self._running = False
        if self._ser_imu:
            try:
                self._ser_imu.close()
            except Exception:
                pass
        if self._ser_lidar:
            try:
                self._ser_lidar.close()
            except Exception:
                pass

    def get(self) -> SensorData:
        with self._lock:
            return SensorData(**self._data.__dict__)

    # ── Main loop ─────────────────────────────────────────────────────────────
    def _loop(self):
        while self._running:
            try:
                if self._mav and self._mav.connected:
                    self._read_mavlink()
                elif self._serial_port:
                    self._read_serial()
                else:
                    self._simulate()
            except Exception as e:
                print(f"[SensorHub] Error: {e}")
            time.sleep(0.02)   # 50 Hz

    # ── MAVLink source ────────────────────────────────────────────────────────
    def _read_mavlink(self):
        telem = self._mav.get_telemetry()
        now   = time.time()
        dt    = max(now - self._prev_t, 0.001)

        roll  = telem.get("roll",  0.0)
        pitch = telem.get("pitch", 0.0)
        yaw   = telem.get("yaw",   0.0)

        rr = (roll  - self._prev_roll)  / dt
        pr = (pitch - self._prev_pitch) / dt
        yr = (yaw   - self._prev_yaw)   / dt

        self._prev_roll, self._prev_pitch, self._prev_yaw = roll, pitch, yaw
        self._prev_t = now

        # LiDAR from MAVLink DISTANCE_SENSOR (if FC has rangefinder)
        lidar_dist = telem.get("lidar_dist", -1.0)
        lidar_ok   = lidar_dist > 0

        tilt = math.sqrt(roll**2 + pitch**2)

        with self._lock:
            self._data.roll        = roll
            self._data.pitch       = pitch
            self._data.yaw         = yaw
            self._data.roll_rate   = round(rr, 2)
            self._data.pitch_rate  = round(pr, 2)
            self._data.yaw_rate    = round(yr, 2)
            self._data.gyro_ok     = True
            self._data.lidar_dist  = lidar_dist
            self._data.lidar_ok    = lidar_ok
            self._data.altitude_lidar = lidar_dist if lidar_ok else -1.0
            self._data.tilt_angle  = round(tilt, 2)
            self._data.timestamp   = now

    # ── Serial source (TFmini LiDAR + MPU6050 IMU) ───────────────────────────
    def _read_serial(self):
        """
        Reads TFmini-S LiDAR over serial.
        TFmini-S protocol: 9 bytes, header 0x59 0x59
        """
        try:
            import serial
            if self._ser_lidar is None:
                self._ser_lidar = serial.Serial(
                    self._serial_port, self._serial_baud, timeout=0.1)
                print(f"[SensorHub] LiDAR serial opened: {self._serial_port}")

            buf = self._ser_lidar.read(9)
            if len(buf) == 9 and buf[0] == 0x59 and buf[1] == 0x59:
                dist_cm = buf[2] + buf[3] * 256
                dist_m  = dist_cm / 100.0
                with self._lock:
                    self._data.lidar_dist     = dist_m
                    self._data.lidar_ok       = (0.2 <= dist_m <= 40.0)
                    self._data.altitude_lidar = dist_m
                    self._data.timestamp      = time.time()
        except ImportError:
            print("[SensorHub] pyserial not installed — pip install pyserial")
        except Exception as e:
            print(f"[SensorHub] Serial read error: {e}")
            self._ser_lidar = None

    # ── Simulated source (test mode) ──────────────────────────────────────────
    def _simulate(self):
        """Gentle sine-wave simulation for UI testing without hardware."""
        t = time.time()
        roll  = round(5.0  * math.sin(t * 0.7), 2)
        pitch = round(3.0  * math.sin(t * 0.5), 2)
        yaw   = round((t * 20) % 360, 1)
        dist  = round(2.0 + 1.5 * math.sin(t * 0.3), 2)
        tilt  = math.sqrt(roll**2 + pitch**2)
        with self._lock:
            self._data.roll           = roll
            self._data.pitch          = pitch
            self._data.yaw            = yaw
            self._data.roll_rate      = round(5.0 * math.cos(t * 0.7) * 0.7, 2)
            self._data.pitch_rate     = round(3.0 * math.cos(t * 0.5) * 0.5, 2)
            self._data.yaw_rate       = 20.0
            self._data.gyro_ok        = True
            self._data.lidar_dist     = dist
            self._data.lidar_ok       = True
            self._data.altitude_lidar = dist
            self._data.tilt_angle     = round(tilt, 2)
            self._data.timestamp      = t
