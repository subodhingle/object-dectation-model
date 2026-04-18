"""
Mission Planner Bridge
======================
Connects to Mission Planner (or direct FC) via MAVLink AND to the
Drone AI system via UDP port 9000.

What it does:
  1. Reads live telemetry from Mission Planner (MAVLink)
  2. Forwards it to the Drone AI system via UDP
  3. Reads detection/tracking state from Drone AI system
  4. Displays a unified dashboard in the terminal
  5. Lets you send commands to both systems from one place

Connection diagram:
  Flight Controller
       |
       | MAVLink (USB/serial/UDP)
       v
  Mission Planner (port 14550)
       |
       | UDP output (port 14551)
       v
  This bridge script  <──────────────────────────────────────────────
       |                                                             |
       | UDP port 9000 (subscribe + commands)                       |
       v                                                             |
  Drone AI System (main.py)  ──── telemetry push 10Hz ─────────────>|

Usage:
  # Mission Planner already open, forwarding to 14551:
  python drone_ai_system/utils/mp_bridge.py

  # Direct FC connection (no Mission Planner):
  python drone_ai_system/utils/mp_bridge.py --mavlink COM3
  python drone_ai_system/utils/mp_bridge.py --mavlink udp:127.0.0.1:14550

  # Drone AI on different machine:
  python drone_ai_system/utils/mp_bridge.py --drone-ip 192.168.1.100
"""
import socket
import json
import threading
import time
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# ── MAVLink reader ────────────────────────────────────────────────────────────
class MissionPlannerReader:
    def __init__(self, connection: str, baud: int = 57600):
        self._conn_str = connection
        self._baud     = baud
        self._master   = None
        self.connected = False
        self._telem    = {}
        self._lock     = threading.Lock()
        self._running  = False

    def connect(self) -> bool:
        try:
            from pymavlink import mavutil
            self._mav = mavutil
            print(f"[MP] Connecting → {self._conn_str}")
            self._master = mavutil.mavlink_connection(
                self._conn_str,
                baud=self._baud if "COM" in self._conn_str or "tty" in self._conn_str else None
            )
            msg = self._master.wait_heartbeat(timeout=15)
            if msg is None:
                print("[MP] No heartbeat received")
                return False
            print(f"[MP] Connected — sysid={self._master.target_system}")
            self.connected = True
            self._request_streams()
            self._running = True
            threading.Thread(target=self._loop, daemon=True, name="MPReader").start()
            return True
        except Exception as e:
            print(f"[MP] Connection error: {e}")
            return False

    def _request_streams(self):
        from pymavlink import mavutil
        for sid, rate in [
            (mavutil.mavlink.MAV_DATA_STREAM_POSITION,        10),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,          10),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,           4),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,  4),
            (mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,      4),
        ]:
            self._master.mav.request_data_stream_send(
                self._master.target_system,
                self._master.target_component,
                sid, rate, 1)

    def _loop(self):
        from pymavlink import mavutil
        while self._running:
            try:
                msg = self._master.recv_match(blocking=True, timeout=1.0)
                if msg is None:
                    continue
                t = msg.get_type()
                with self._lock:
                    if t == "GLOBAL_POSITION_INT":
                        self._telem.update({
                            "lat": msg.lat/1e7, "lon": msg.lon/1e7,
                            "alt_msl": msg.alt/1000.0,
                            "alt_rel": msg.relative_alt/1000.0,
                            "heading": msg.hdg//100,
                            "vx": msg.vx/100.0, "vy": msg.vy/100.0, "vz": msg.vz/100.0,
                        })
                    elif t == "ATTITUDE":
                        self._telem.update({
                            "roll":  round(msg.roll*57.3, 1),
                            "pitch": round(msg.pitch*57.3, 1),
                            "yaw":   round(msg.yaw*57.3, 1),
                            "rollspeed":  round(msg.rollspeed, 3),
                            "pitchspeed": round(msg.pitchspeed, 3),
                            "yawspeed":   round(msg.yawspeed, 3),
                        })
                    elif t == "VFR_HUD":
                        self._telem.update({
                            "groundspeed": round(msg.groundspeed, 1),
                            "airspeed":    round(msg.airspeed, 1),
                            "alt_rel":     round(msg.alt, 1),
                            "throttle":    msg.throttle,
                        })
                    elif t == "SYS_STATUS":
                        self._telem.update({
                            "battery_v":   round(msg.voltage_battery/1000.0, 2),
                            "battery_pct": msg.battery_remaining,
                            "battery_ma":  msg.current_battery,
                        })
                    elif t == "GPS_RAW_INT":
                        self._telem.update({
                            "gps_fix":    msg.fix_type,
                            "satellites": msg.satellites_visible,
                            "hdop":       msg.eph/100.0 if msg.eph != 65535 else 99.9,
                        })
                    elif t == "HEARTBEAT":
                        mode = mavutil.mode_string_v10(msg)
                        self._telem.update({
                            "mode":  mode,
                            "armed": bool(msg.base_mode &
                                          mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED),
                        })
                    elif t == "DISTANCE_SENSOR":
                        self._telem["lidar_dist"] = round(msg.current_distance/100.0, 3)
                    elif t == "SCALED_IMU2":
                        self._telem.update({
                            "accel_x": round(msg.xacc*0.00981, 3),
                            "accel_y": round(msg.yacc*0.00981, 3),
                            "accel_z": round(msg.zacc*0.00981, 3),
                        })
                    self._telem["ts"] = time.time()
            except Exception:
                pass

    def get(self) -> dict:
        with self._lock:
            return dict(self._telem)

    def send_velocity(self, vx, vy, vz, yaw_rate=0.0):
        if not self.connected:
            return
        from pymavlink import mavutil
        self._master.mav.set_position_target_local_ned_send(
            0,
            self._master.target_system, self._master.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            0b0000111111000111,
            0, 0, 0, vx, vy, vz, 0, 0, 0, 0, yaw_rate)

    def set_mode(self, mode: str):
        if not self.connected:
            return
        from pymavlink import mavutil
        mode_id = self._master.mode_mapping().get(mode)
        if mode_id:
            self._master.mav.set_mode_send(
                self._master.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id)

    def arm(self):
        if self.connected:
            self._master.arducopter_arm()

    def land(self):
        if not self.connected:
            return
        from pymavlink import mavutil
        self._master.mav.command_long_send(
            self._master.target_system, self._master.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0,0,0,0,0,0,0)

    def disconnect(self):
        self._running = False
        if self._master:
            self._master.close()


# ── Drone AI UDP client ───────────────────────────────────────────────────────
class DroneAIClient:
    def __init__(self, host: str, port: int = 9000):
        self._host   = host
        self._port   = port
        self._sock   = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("", 0))
        self._sock.settimeout(1.0)
        self._latest = {}
        self._lock   = threading.Lock()
        self._running = False

    def connect(self):
        self._running = True
        threading.Thread(target=self._recv_loop, daemon=True, name="AIClient").start()
        # Subscribe to telemetry stream
        self._send({"cmd": "subscribe"})
        print(f"[AI] Subscribed to {self._host}:{self._port}")

    def _recv_loop(self):
        while self._running:
            try:
                data, _ = self._sock.recvfrom(8192)
                msg = json.loads(data.decode())
                if msg.get("type") == "telemetry":
                    with self._lock:
                        self._latest = msg
            except socket.timeout:
                continue
            except Exception:
                pass

    def _send(self, cmd: dict):
        try:
            self._sock.sendto(json.dumps(cmd).encode(), (self._host, self._port))
        except Exception as e:
            print(f"[AI] Send error: {e}")

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def lock(self, track_id=None):
        cmd = {"cmd": "lock"}
        if track_id is not None:
            cmd["track_id"] = track_id
        self._send(cmd)

    def unlock(self):
        self._send({"cmd": "unlock"})

    def follow(self, enabled: bool):
        self._send({"cmd": "follow", "enabled": enabled})

    def group(self, name: str):
        self._send({"cmd": "group", "group": name})

    def stop(self):
        self._running = False
        self._sock.close()


# ── Unified dashboard ─────────────────────────────────────────────────────────
def render(mp: dict, ai: dict):
    os.system("cls" if os.name == "nt" else "clear")
    print("=" * 70)
    print("  MISSION PLANNER + DRONE AI — UNIFIED DASHBOARD")
    print("=" * 70)

    # Mission Planner telemetry
    print("\n  [MISSION PLANNER / FLIGHT CONTROLLER]")
    if mp:
        armed = mp.get("armed", False)
        print(f"    Mode     : {mp.get('mode','---')}  "
              f"Armed: {'YES' if armed else 'NO'}")
        print(f"    Alt      : {mp.get('alt_rel', 0):.1f} m MSL")
        print(f"    Speed    : {mp.get('groundspeed', 0):.1f} m/s  "
              f"Heading: {mp.get('heading', 0)}°")
        print(f"    Battery  : {mp.get('battery_pct', -1)}%  "
              f"{mp.get('battery_v', 0):.1f}V")
        print(f"    GPS      : fix={mp.get('gps_fix', 0)}  "
              f"sats={mp.get('satellites', 0)}  "
              f"hdop={mp.get('hdop', 99):.1f}")
        print(f"    Roll/Pitch: {mp.get('roll', 0):.1f}° / "
              f"{mp.get('pitch', 0):.1f}°  "
              f"Yaw: {mp.get('yaw', 0):.1f}°")
        print(f"    Lat/Lon  : {mp.get('lat', 0):.6f}, {mp.get('lon', 0):.6f}")
        ld = mp.get("lidar_dist", -1)
        if ld and ld > 0:
            print(f"    LiDAR    : {ld:.2f} m")
    else:
        print("    Not connected")

    # Drone AI state
    print("\n  [DRONE AI SYSTEM]")
    if ai:
        age = time.time() - ai.get("ts", 0)
        print(f"    Last update : {age*1000:.0f}ms ago")
        lid = ai.get("locked_id")
        print(f"    Target group: {ai.get('target_group','---')}")
        print(f"    Locked ID   : {'ID ' + str(lid) if lid else 'NONE'}")
        print(f"    Follow      : {'ON' if ai.get('follow') else 'OFF'}  "
              f"Direction: {ai.get('direction','---')}")
        vel = ai.get("velocities", {})
        print(f"    PID vel     : yaw={vel.get('yaw',0):+.3f}  "
              f"fwd={vel.get('fwd',0):+.3f}  "
              f"vert={vel.get('vert',0):+.3f}")
        tracks = ai.get("tracks", [])
        print(f"    Tracks ({len(tracks)}):")
        for t in tracks[:5]:
            mark = " <-- LOCKED" if t["id"] == lid else ""
            print(f"      ID:{t['id']:>3}  {t['class']:<12}  "
                  f"conf:{t['conf']:.2f}  bbox:{t['bbox']}{mark}")
    else:
        print("    Not connected / no data yet")

    print("\n" + "-"*70)
    print("  Commands: lock [id]  unlock  follow on|off  group <name>")
    print("            mode <GUIDED|LOITER|RTL>  arm  land  quit")
    print("-"*70)
    print("> ", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Mission Planner + Drone AI Bridge")
    parser.add_argument("--mavlink",  default="udp:127.0.0.1:14551",
                        help="MAVLink connection (default: udp:127.0.0.1:14551)")
    parser.add_argument("--baud",     type=int, default=57600)
    parser.add_argument("--drone-ip", default="127.0.0.1",
                        help="Drone AI system IP (default: 127.0.0.1)")
    parser.add_argument("--drone-port", type=int, default=9000)
    parser.add_argument("--no-mavlink", action="store_true",
                        help="Skip MAVLink, connect to Drone AI only")
    args = parser.parse_args()

    # Connect to Mission Planner
    mp_reader = None
    if not args.no_mavlink:
        mp_reader = MissionPlannerReader(args.mavlink, args.baud)
        if not mp_reader.connect():
            print("[MP] Failed to connect — continuing without MAVLink")
            mp_reader = None

    # Connect to Drone AI system
    ai_client = DroneAIClient(args.drone_ip, args.drone_port)
    ai_client.connect()

    # Dashboard refresh thread
    def dashboard_loop():
        while True:
            mp_data = mp_reader.get() if mp_reader else {}
            ai_data = ai_client.get()
            render(mp_data, ai_data)
            time.sleep(0.1)

    threading.Thread(target=dashboard_loop, daemon=True).start()
    time.sleep(0.3)

    # Command loop
    while True:
        try:
            line = input().strip()
            if not line:
                continue
            parts = line.split()
            cmd   = parts[0].lower()

            if cmd == "quit":
                break
            elif cmd == "lock":
                tid = int(parts[1]) if len(parts) > 1 else None
                ai_client.lock(tid)
            elif cmd == "unlock":
                ai_client.unlock()
            elif cmd == "follow" and len(parts) == 2:
                ai_client.follow(parts[1].lower() == "on")
            elif cmd == "group" and len(parts) >= 2:
                ai_client.group(" ".join(parts[1:]))
            elif cmd == "mode" and len(parts) == 2 and mp_reader:
                mp_reader.set_mode(parts[1].upper())
            elif cmd == "arm" and mp_reader:
                mp_reader.arm()
            elif cmd == "land" and mp_reader:
                mp_reader.land()
            else:
                print(f"  Unknown: {line}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"  Error: {e}")

    if mp_reader:
        mp_reader.disconnect()
    ai_client.stop()
    print("\nBridge disconnected.")


if __name__ == "__main__":
    main()
