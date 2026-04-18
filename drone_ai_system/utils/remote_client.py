"""
Remote Telemetry + Control Client
Connects to the drone over UDP port 9000.
Receives live telemetry at 10Hz and sends control commands.

Usage:
    python drone_ai_system/utils/remote_client.py --host 192.168.1.100
    python drone_ai_system/utils/remote_client.py --host 127.0.0.1 --port 9000
"""
import socket
import json
import threading
import time
import argparse
import os


def clear():
    os.system("cls" if os.name == "nt" else "clear")


class TelemetryDisplay:
    def __init__(self):
        self._latest = {}
        self._lock   = threading.Lock()
        self._running = False

    def update(self, data: dict):
        with self._lock:
            self._latest = data

    def start(self):
        self._running = True
        threading.Thread(target=self._render_loop, daemon=True).start()

    def stop(self):
        self._running = False

    def _render_loop(self):
        while self._running:
            with self._lock:
                d = dict(self._latest)
            if d:
                self._render(d)
            time.sleep(0.1)

    def _render(self, d: dict):
        clear()
        ts = d.get("ts", 0)
        age = time.time() - ts

        print("=" * 60)
        print("  DRONE AI — LIVE TELEMETRY  (Ctrl+C to exit)")
        print(f"  Last update: {age*1000:.0f}ms ago")
        print("=" * 60)

        # Lock status
        lid = d.get("locked_id")
        grp = d.get("target_group", "---")
        flw = d.get("follow", False)
        drn = d.get("direction", "---")
        print(f"\n  TARGET")
        print(f"    Group   : {grp}")
        print(f"    Locked  : {'ID ' + str(lid) if lid else 'NONE'}")
        print(f"    Follow  : {'ON' if flw else 'OFF'}  Direction: {drn}")

        # Velocities
        vel = d.get("velocities", {})
        print(f"\n  PID VELOCITIES")
        print(f"    Yaw  : {vel.get('yaw', 0):+.3f}")
        print(f"    Fwd  : {vel.get('fwd', 0):+.3f}")
        print(f"    Vert : {vel.get('vert', 0):+.3f}")

        # Tracks
        tracks = d.get("tracks", [])
        print(f"\n  TRACKS ({len(tracks)} detected)")
        for t in tracks[:6]:
            marker = " <-- LOCKED" if t["id"] == lid else ""
            print(f"    ID:{t['id']:>3}  {t['class']:<12}  "
                  f"conf:{t['conf']:.2f}  bbox:{t['bbox']}{marker}")

        # Drone telemetry
        drone = d.get("drone", {})
        if drone:
            print(f"\n  DRONE TELEMETRY")
            print(f"    Mode    : {drone.get('mode','---')}  "
                  f"Armed: {'YES' if drone.get('armed') else 'NO'}")
            print(f"    Alt     : {drone.get('alt', 0):.1f} m")
            print(f"    Speed   : {drone.get('groundspeed', 0):.1f} m/s  "
                  f"Heading: {drone.get('heading', 0)}°")
            print(f"    Battery : {drone.get('battery_pct', -1)}%  "
                  f"{drone.get('battery_v', 0):.1f}V")
            print(f"    GPS fix : {drone.get('gps_fix', 0)}")
            print(f"    Roll/Pitch: {drone.get('roll', 0):.1f}° / "
                  f"{drone.get('pitch', 0):.1f}°")
            lidar = drone.get("lidar_dist", -1)
            print(f"    LiDAR   : {lidar:.2f} m" if lidar >= 0 else "    LiDAR   : no sensor")

        # Sensors
        sensors = d.get("sensors", {})
        if sensors:
            print(f"\n  IMU / SENSORS")
            print(f"    Roll  : {sensors.get('roll', 0):+.1f} deg")
            print(f"    Pitch : {sensors.get('pitch', 0):+.1f} deg")
            print(f"    Yaw   : {sensors.get('yaw', 0):+.1f} deg")
            print(f"    Tilt  : {sensors.get('tilt', 0):.1f} deg")
            ld = sensors.get("lidar_dist", -1)
            lok = sensors.get("lidar_ok", False)
            print(f"    LiDAR : {ld:.2f} m {'OK' if lok else '(no sensor)'}")

        print("\n" + "-"*60)
        print("  Commands: lock <id>  unlock  follow on|off  group <name>")
        print("            status  subscribe  quit")
        print("-"*60)
        print("> ", end="", flush=True)


def send_cmd(sock, host, port, cmd: dict) -> dict:
    data = json.dumps(cmd).encode()
    sock.sendto(data, (host, port))
    try:
        sock.settimeout(2.0)
        reply, _ = sock.recvfrom(4096)
        return json.loads(reply.decode())
    except socket.timeout:
        return {"error": "timeout"}


def recv_loop(sock, display: TelemetryDisplay):
    """Background thread — receives telemetry pushes from drone."""
    sock.settimeout(1.0)
    while True:
        try:
            data, _ = sock.recvfrom(8192)
            msg = json.loads(data.decode())
            if msg.get("type") == "telemetry":
                display.update(msg)
        except socket.timeout:
            continue
        except Exception:
            break


def main():
    parser = argparse.ArgumentParser(description="Drone Remote Telemetry + Control")
    parser.add_argument("--host", default="127.0.0.1", help="Drone IP address")
    parser.add_argument("--port", type=int, default=9000, help="UDP port")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", 0))   # bind to random local port for receiving telemetry

    display = TelemetryDisplay()
    display.start()

    # Start receiving telemetry
    threading.Thread(target=recv_loop, args=(sock, display),
                     daemon=True).start()

    # Subscribe to telemetry stream
    reply = send_cmd(sock, args.host, args.port, {"cmd": "subscribe"})
    print(f"\nConnected to {args.host}:{args.port}")
    print(f"Subscribed to telemetry stream. Reply: {reply}")
    time.sleep(0.5)

    while True:
        try:
            line = input().strip()
            if not line:
                continue
            parts = line.split()
            cmd_name = parts[0].lower()

            if cmd_name == "quit":
                break
            elif cmd_name == "lock":
                if len(parts) == 2:
                    send_cmd(sock, args.host, args.port,
                             {"cmd": "lock", "track_id": int(parts[1])})
                else:
                    send_cmd(sock, args.host, args.port, {"cmd": "lock"})
            elif cmd_name == "unlock":
                send_cmd(sock, args.host, args.port, {"cmd": "unlock"})
            elif cmd_name == "follow" and len(parts) == 2:
                send_cmd(sock, args.host, args.port,
                         {"cmd": "follow", "enabled": parts[1].lower() == "on"})
            elif cmd_name == "group" and len(parts) >= 2:
                send_cmd(sock, args.host, args.port,
                         {"cmd": "group", "group": " ".join(parts[1:])})
            elif cmd_name == "status":
                r = send_cmd(sock, args.host, args.port, {"cmd": "status"})
                print(f"  Status: {r}")
            elif cmd_name == "subscribe":
                send_cmd(sock, args.host, args.port, {"cmd": "subscribe"})
            else:
                print("  Unknown command")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"  Error: {e}")

    display.stop()
    sock.close()
    print("\nDisconnected.")


if __name__ == "__main__":
    main()
