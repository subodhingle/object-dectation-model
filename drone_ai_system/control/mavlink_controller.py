"""
MAVLink controller — Mission Planner compatible.

Connection topology:
  Drone FC  ──telemetry──►  Mission Planner (GCS) on port 14550
                         ──telemetry──►  This system on port 14551  (via MP's UDP output)

  OR direct (no Mission Planner open):
  Drone FC  ──telemetry──►  This system on port 14550

Mission Planner setup (one-time):
  1. Connect your FC in Mission Planner normally.
  2. Config → Planner → "Output this data to IP" → add 127.0.0.1:14551
     (or use a second UDP port on the same machine)
  3. This system connects to udp:127.0.0.1:14551

Alternatively connect directly via serial (COM port) or UDP without MP open.
"""
from pymavlink import mavutil
import threading
import time
from typing import Optional, Dict


# Telemetry refresh rates (seconds between requests)
_TELEM_INTERVAL = 0.5


class MAVLinkController:
    def __init__(self, connection_string: str, baud: int = 57600):
        self.connection_string = connection_string
        self.baud              = baud
        self.master            = None
        self.connected         = False

        # Live telemetry (updated by background thread)
        self.telemetry: Dict = {
            "lat":          0.0,
            "lon":          0.0,
            "alt_msl":      0.0,
            "alt_rel":      0.0,
            "heading":      0,
            "groundspeed":  0.0,
            "airspeed":     0.0,
            "battery_v":    0.0,
            "battery_pct":  -1,
            "mode":         "UNKNOWN",
            "armed":        False,
            "gps_fix":      0,
            "satellites":   0,
            # Gyro / IMU
            "roll":         0.0,
            "pitch":        0.0,
            "yaw":          0.0,
            "rollspeed":    0.0,   # rad/s raw from ATTITUDE
            "pitchspeed":   0.0,
            "yawspeed":     0.0,
            "accel_x":      0.0,   # m/s² from RAW_IMU (scaled)
            "accel_y":      0.0,
            "accel_z":      0.0,
            "gyro_x":       0.0,   # rad/s from RAW_IMU
            "gyro_y":       0.0,
            "gyro_z":       0.0,
            # LiDAR / rangefinder
            "lidar_dist":   -1.0,  # metres, -1 = no sensor
            "lidar_min":    0.2,
            "lidar_max":    40.0,
            # Velocity
            "vx":           0.0,
            "vy":           0.0,
            "vz":           0.0,
        }
        self._telem_lock   = threading.Lock()
        self._telem_thread = None
        self._stop_telem   = False

    # ── Connect ───────────────────────────────────────────────────────────────
    def connect(self, timeout: int = 15) -> bool:
        try:
            print(f"[MAVLink] Connecting → {self.connection_string}")
            if "udp:" in self.connection_string or "tcp:" in self.connection_string:
                self.master = mavutil.mavlink_connection(self.connection_string)
            else:
                self.master = mavutil.mavlink_connection(
                    self.connection_string, baud=self.baud)

            print(f"[MAVLink] Waiting for heartbeat (timeout={timeout}s)...")
            msg = self.master.wait_heartbeat(timeout=timeout)
            if msg is None:
                print("[MAVLink] No heartbeat — check connection / Mission Planner UDP output")
                return False

            print(f"[MAVLink] Heartbeat received — "
                  f"sysid={self.master.target_system} "
                  f"compid={self.master.target_component}")
            self.connected = True

            # Request all data streams from FC
            self._request_data_streams()

            # Start background telemetry reader
            self._stop_telem   = False
            self._telem_thread = threading.Thread(
                target=self._telemetry_loop, daemon=True, name="MAVTelem")
            self._telem_thread.start()

            return True

        except Exception as e:
            print(f"[MAVLink] Connection error: {e}")
            return False

    # ── Request data streams ──────────────────────────────────────────────────
    def _request_data_streams(self):
        """Ask FC to send all telemetry at reasonable rates."""
        streams = [
            (mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,      4),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,  4),
            (mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS,      4),
            (mavutil.mavlink.MAV_DATA_STREAM_POSITION,         10),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,           10),  # attitude
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,           4),   # VFR HUD
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA3,           4),
        ]
        for stream_id, rate in streams:
            self.master.mav.request_data_stream_send(
                self.master.target_system,
                self.master.target_component,
                stream_id, rate, 1)

    # ── Telemetry loop (background) ───────────────────────────────────────────
    def _telemetry_loop(self):
        while not self._stop_telem and self.connected:
            try:
                msg = self.master.recv_match(blocking=True, timeout=1.0)
                if msg is None:
                    continue
                mtype = msg.get_type()

                with self._telem_lock:
                    if mtype == "GLOBAL_POSITION_INT":
                        self.telemetry["lat"]       = msg.lat / 1e7
                        self.telemetry["lon"]       = msg.lon / 1e7
                        self.telemetry["alt_msl"]   = msg.alt / 1000.0
                        self.telemetry["alt_rel"]   = msg.relative_alt / 1000.0
                        self.telemetry["heading"]   = msg.hdg / 100
                        self.telemetry["vx"]        = msg.vx / 100.0
                        self.telemetry["vy"]        = msg.vy / 100.0
                        self.telemetry["vz"]        = msg.vz / 100.0

                    elif mtype == "ATTITUDE":
                        self.telemetry["roll"]       = round(msg.roll  * 57.3, 1)
                        self.telemetry["pitch"]      = round(msg.pitch * 57.3, 1)
                        self.telemetry["yaw"]        = round(msg.yaw   * 57.3, 1)
                        self.telemetry["rollspeed"]  = round(msg.rollspeed,  3)
                        self.telemetry["pitchspeed"] = round(msg.pitchspeed, 3)
                        self.telemetry["yawspeed"]   = round(msg.yawspeed,   3)

                    elif mtype == "SCALED_IMU2" or mtype == "SCALED_IMU":
                        # Values in milli-g and milli-rad/s
                        self.telemetry["accel_x"] = round(msg.xacc  * 0.00981, 3)
                        self.telemetry["accel_y"] = round(msg.yacc  * 0.00981, 3)
                        self.telemetry["accel_z"] = round(msg.zacc  * 0.00981, 3)
                        self.telemetry["gyro_x"]  = round(msg.xgyro * 0.001,   4)
                        self.telemetry["gyro_y"]  = round(msg.ygyro * 0.001,   4)
                        self.telemetry["gyro_z"]  = round(msg.zgyro * 0.001,   4)

                    elif mtype == "DISTANCE_SENSOR":
                        # MAVLink rangefinder / LiDAR (TFmini, Garmin, etc.)
                        dist_m = msg.current_distance / 100.0   # cm → m
                        self.telemetry["lidar_dist"] = round(dist_m, 3)
                        self.telemetry["lidar_min"]  = msg.min_distance / 100.0
                        self.telemetry["lidar_max"]  = msg.max_distance / 100.0

                    elif mtype == "VFR_HUD":
                        self.telemetry["groundspeed"] = round(msg.groundspeed, 1)
                        self.telemetry["airspeed"]    = round(msg.airspeed, 1)
                        self.telemetry["alt_rel"]     = round(msg.alt, 1)

                    elif mtype == "SYS_STATUS":
                        v = msg.voltage_battery / 1000.0
                        self.telemetry["battery_v"]   = round(v, 2)
                        self.telemetry["battery_pct"] = msg.battery_remaining

                    elif mtype == "GPS_RAW_INT":
                        self.telemetry["gps_fix"]    = msg.fix_type
                        self.telemetry["satellites"] = msg.satellites_visible

                    elif mtype == "HEARTBEAT":
                        mode = mavutil.mode_string_v10(msg)
                        self.telemetry["mode"]  = mode
                        self.telemetry["armed"] = bool(
                            msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

            except Exception as e:
                if not self._stop_telem:
                    print(f"[MAVLink] Telemetry error: {e}")

    def get_telemetry(self) -> Dict:
        with self._telem_lock:
            return dict(self.telemetry)

    # ── Arm / Disarm ──────────────────────────────────────────────────────────
    def arm(self) -> bool:
        if not self.connected:
            return False
        self.master.arducopter_arm()
        self.master.motors_armed_wait()
        print("[MAVLink] Armed")
        return True

    def disarm(self) -> bool:
        if not self.connected:
            return False
        self.master.arducopter_disarm()
        self.master.motors_disarmed_wait()
        print("[MAVLink] Disarmed")
        return True

    # ── Mode ──────────────────────────────────────────────────────────────────
    def set_mode(self, mode: str) -> bool:
        if not self.connected:
            return False
        mode_id = self.master.mode_mapping().get(mode)
        if mode_id is None:
            print(f"[MAVLink] Unknown mode: {mode}")
            return False
        self.master.mav.set_mode_send(
            self.master.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id)
        print(f"[MAVLink] Mode → {mode}")
        return True

    def ensure_guided(self) -> bool:
        """Switch to GUIDED if not already — required for velocity commands."""
        telem = self.get_telemetry()
        if "GUIDED" not in telem["mode"].upper():
            return self.set_mode("GUIDED")
        return True

    # ── Takeoff ───────────────────────────────────────────────────────────────
    def takeoff(self, altitude: float) -> bool:
        if not self.connected:
            return False
        self.ensure_guided()
        time.sleep(0.5)
        self.arm()
        time.sleep(1.0)
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0, 0, 0, 0, 0, 0, 0, altitude)
        print(f"[MAVLink] Takeoff → {altitude}m")
        return True

    # ── Land ──────────────────────────────────────────────────────────────────
    def land(self) -> bool:
        if not self.connected:
            return False
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            0, 0, 0, 0, 0, 0, 0, 0)
        print("[MAVLink] Land command sent")
        return True

    # ── RTL ───────────────────────────────────────────────────────────────────
    def return_to_launch(self) -> bool:
        if not self.connected:
            return False
        self.set_mode("RTL")
        print("[MAVLink] RTL command sent")
        return True

    # ── Velocity command (used by follow engine) ──────────────────────────────
    def send_velocity_command(self, vx: float, vy: float, vz: float,
                               yaw_rate: float = 0.0):
        """
        Send body-frame velocity command.
        vx=forward, vy=right, vz=down, yaw_rate=rad/s
        Automatically ensures GUIDED mode.
        """
        if not self.connected:
            return
        self.master.mav.set_position_target_local_ned_send(
            0,
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            0b0000111111000111,   # use vx vy vz yaw_rate only
            0, 0, 0,
            vx, vy, vz,
            0, 0, 0,
            0, yaw_rate)

    # ── Position command ──────────────────────────────────────────────────────
    def send_position_command(self, lat: float, lon: float, alt: float):
        """Fly to GPS coordinate (GUIDED mode)."""
        if not self.connected:
            return
        self.master.mav.set_position_target_global_int_send(
            0,
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            0b0000111111111000,   # position only
            int(lat * 1e7), int(lon * 1e7), alt,
            0, 0, 0,
            0, 0, 0,
            0, 0)

    # ── Disconnect ────────────────────────────────────────────────────────────
    def disconnect(self):
        self._stop_telem = True
        if self.master:
            self.master.close()
        self.connected = False
        print("[MAVLink] Disconnected")
