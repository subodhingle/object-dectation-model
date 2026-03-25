"""
Remote lock client — run this on any machine to control target locking remotely.
Usage:
    python utils/remote_client.py --host 192.168.1.100 --port 9000
"""
import socket
import json
import argparse


def send_cmd(sock, host, port, cmd: dict):
    data = json.dumps(cmd).encode()
    sock.sendto(data, (host, port))
    try:
        sock.settimeout(2.0)
        reply, _ = sock.recvfrom(1024)
        print(f"  ACK: {reply.decode()}")
    except socket.timeout:
        print("  No reply (timeout)")


def main():
    parser = argparse.ArgumentParser(description="Drone Remote Lock Client")
    parser.add_argument("--host", default="127.0.0.1", help="Drone IP address")
    parser.add_argument("--port", type=int, default=9000, help="UDP port")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print(f"\nRemote Lock Client → {args.host}:{args.port}")
    print("Commands:")
    print("  lock <track_id>     — lock onto track ID")
    print("  unlock              — release lock")
    print("  group <name>        — set target group (Person/Drone UAV/Vehicle/Animal/All Objects)")
    print("  follow on|off       — toggle follow mode")
    print("  status              — request status")
    print("  quit                — exit\n")

    while True:
        try:
            line = input("> ").strip()
            if not line:
                continue

            parts = line.split()
            cmd_name = parts[0].lower()

            if cmd_name == "quit":
                break
            elif cmd_name == "lock" and len(parts) == 2:
                send_cmd(sock, args.host, args.port,
                         {"cmd": "lock", "track_id": int(parts[1])})
            elif cmd_name == "unlock":
                send_cmd(sock, args.host, args.port, {"cmd": "unlock"})
            elif cmd_name == "group" and len(parts) >= 2:
                group = " ".join(parts[1:])
                send_cmd(sock, args.host, args.port, {"cmd": "group", "group": group})
            elif cmd_name == "follow" and len(parts) == 2:
                enabled = parts[1].lower() == "on"
                send_cmd(sock, args.host, args.port, {"cmd": "follow", "enabled": enabled})
            elif cmd_name == "status":
                send_cmd(sock, args.host, args.port, {"cmd": "status"})
            else:
                print("  Unknown command")

        except KeyboardInterrupt:
            break

    sock.close()


if __name__ == "__main__":
    main()
