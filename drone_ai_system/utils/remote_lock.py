"""
Remote Telemetry + Control Server — UDP port 9000
Two-way channel:
  RECEIVE  — JSON commands (lock, unlock, follow, group, status)
  SEND     — Live telemetry pushed to all connected clients at 10Hz

Protocol:
  Client → Drone  (commands):
    {"cmd": "lock",   "track_id": 3}
    {"cmd": "unlock"}
    {"cmd": "group",  "group": "Person"}
    {"cmd": "follow", "enabled": true}
    {"cmd": "status"}
    {"cmd": "subscribe"}   ← register for telemetry push stream

  Drone → Client  (telemetry, 10Hz):
    {
      "type":        "telemetry",
      "ts":          1712345678.123,
      "locked_id":   1,
      "target_group":"Person",
      "follow":      true,
      "direction":   "RIGHT",
      "velocities":  {"yaw": 0.12, "fwd": 0.08, "vert": 0.0},
      "tracks":      [{"id":1,"class":"person","bbox":[x1,y1,x2,y2],"conf":0.87}],
      "drone": {
        "alt":        3.2,
        "heading":    45,
        "groundspeed":1.2,
        "battery_pct":85,
        "battery_v":  12.4,
        "mode":       "GUIDED",
        "armed":      true,
        "gps_fix":    3,
        "roll":       1.1,
        "pitch":     -0.5,
        "lidar_dist": 2.3
      },
      "sensors": {
        "roll": 1.1, "pitch": -0.5, "yaw": 45.0,
        "lidar_dist": 2.3, "lidar_ok": true
      }
    }

  Drone → Client  (ACK on every command):
    {"status": "ok", "cmd": "lock", "locked_id": 1}
"""
import socket
import json
import threading
import time
from typing import Callable, Optional, Set, Tuple


class RemoteLockServer:
    def __init__(self, port: int = 9000,
                 on_command: Optional[Callable] = None,
                 telemetry_hz: float = 10.0):
        self.port          = port
        self.on_command    = on_command
        self._telem_hz     = telemetry_hz
        self._sock         = None
        self._running      = False
        self._cmd_thread   = None
        self._telem_thread = None
        self.last_cmd      = None

        # Registered subscribers — set of (ip, port) tuples
        self._subscribers: Set[Tuple[str, int]] = set()
        self._sub_lock = threading.Lock()

        # Telemetry provider — set by DroneAISystem
        self._system = None

    def register_system(self, system):
        """Wire the running DroneAISystem so we can read live state."""
        self._system = system

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("", self.port))
        self._sock.settimeout(0.5)
        self._running = True

        self._cmd_thread = threading.Thread(
            target=self._listen, daemon=True, name="RemoteLock")
        self._telem_thread = threading.Thread(
            target=self._push_telemetry, daemon=True, name="RemoteTelem")

        self._cmd_thread.start()
        self._telem_thread.start()
        print(f"[RemoteLock] Listening on UDP:{self.port}  "
              f"telemetry push @ {self._telem_hz}Hz")

    # ── Command listener ──────────────────────────────────────────────────────
    def _listen(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(2048)
                cmd = json.loads(data.decode())
                self.last_cmd = cmd

                # Auto-subscribe sender to telemetry stream
                with self._sub_lock:
                    self._subscribers.add(addr)

                if self.on_command:
                    self.on_command(cmd, addr)

                # Build ACK with current state
                ack = self._build_ack(cmd)
                self._sock.sendto(json.dumps(ack).encode(), addr)

            except socket.timeout:
                continue
            except json.JSONDecodeError:
                print("[RemoteLock] Invalid JSON")
            except Exception as e:
                if self._running:
                    print(f"[RemoteLock] Error: {e}")

    def _build_ack(self, cmd: dict) -> dict:
        ack = {"status": "ok", "cmd": cmd.get("cmd")}
        if self._system:
            ack["locked_id"]    = self._system._lock_system.locked_track_id
            ack["target_group"] = self._system._lock_system.target_group
            ack["follow"]       = self._system.follow_engine.enabled
        return ack

    # ── Telemetry push loop ───────────────────────────────────────────────────
    def _push_telemetry(self):
        interval = 1.0 / self._telem_hz
        while self._running:
            with self._sub_lock:
                subs = set(self._subscribers)

            if subs and self._system:
                payload = self._build_telemetry()
                data    = json.dumps(payload).encode()
                dead    = set()
                for addr in subs:
                    try:
                        self._sock.sendto(data, addr)
                    except Exception:
                        dead.add(addr)
                if dead:
                    with self._sub_lock:
                        self._subscribers -= dead

            time.sleep(interval)

    def _build_telemetry(self) -> dict:
        sys = self._system
        if sys is None:
            return {"type": "telemetry", "ts": time.time()}

        # Tracks snapshot
        import threading as _t
        with sys._lock:
            tracks = list(sys._last_tracks)

        locked_id = sys._lock_system.locked_track_id
        vel       = sys.follow_engine.velocities

        # Drone telemetry (from SDK or empty)
        drone_telem = {}
        if sys.mavlink_enabled and sys._sdk:
            t = sys._sdk.get_telemetry()
            drone_telem = {
                "alt":         t.get("alt_rel", 0.0),
                "heading":     t.get("heading", 0),
                "groundspeed": t.get("groundspeed", 0.0),
                "battery_pct": t.get("battery_pct", -1),
                "battery_v":   t.get("battery_v", 0.0),
                "mode":        t.get("mode", "---"),
                "armed":       t.get("armed", False),
                "gps_fix":     t.get("gps_fix", 0),
                "roll":        t.get("roll", 0.0),
                "pitch":       t.get("pitch", 0.0),
                "lidar_dist":  t.get("lidar_dist", -1.0),
            }

        # Sensor data
        sensor = sys._sensor_hub.get().to_dict()

        return {
            "type":         "telemetry",
            "ts":           round(time.time(), 3),
            "locked_id":    locked_id,
            "target_group": sys._lock_system.target_group,
            "follow":       sys.follow_engine.enabled,
            "direction":    sys.follow_engine.direction,
            "velocities": {
                "yaw":  round(vel[0], 3),
                "fwd":  round(vel[1], 3),
                "vert": round(vel[2], 3),
            },
            "tracks": [
                {
                    "id":    t["track_id"],
                    "class": t.get("class_name", str(t.get("class", "?"))),
                    "bbox":  list(t["bbox"]),
                    "conf":  round(t.get("conf", 0.0), 2),
                }
                for t in tracks
            ],
            "drone":   drone_telem,
            "sensors": {
                "roll":       sensor.get("roll", 0.0),
                "pitch":      sensor.get("pitch", 0.0),
                "yaw":        sensor.get("yaw", 0.0),
                "lidar_dist": sensor.get("lidar_dist", -1.0),
                "lidar_ok":   sensor.get("lidar_ok", False),
                "tilt":       sensor.get("tilt_angle", 0.0),
            },
        }

    def stop(self):
        self._running = False
        if self._sock:
            self._sock.close()
