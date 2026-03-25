"""
Remote target locking server — UDP listener.
Any device on the same network can send lock commands to this drone.

Protocol (JSON over UDP):
  {"cmd": "lock",   "track_id": 3}          → lock specific track
  {"cmd": "unlock"}                          → release lock
  {"cmd": "group",  "group": "Person"}       → change target group
  {"cmd": "follow", "enabled": true/false}   → toggle follow
  {"cmd": "status"}                          → request status reply

Usage from another device:
  echo '{"cmd":"lock","track_id":2}' | nc -u <drone_ip> 9000
  or use the remote_client.py helper
"""
import socket
import json
import threading
import time
from typing import Callable, Optional


class RemoteLockServer:
    def __init__(self, port: int = 9000, on_command: Optional[Callable] = None):
        """
        Args:
            port: UDP port to listen on
            on_command: callback(cmd_dict) called on every received command
        """
        self.port       = port
        self.on_command = on_command
        self._sock      = None
        self._running   = False
        self._thread    = None
        self.last_cmd   = None

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("", self.port))
        self._sock.settimeout(0.5)
        self._running = True
        self._thread  = threading.Thread(target=self._listen, daemon=True, name="RemoteLock")
        self._thread.start()
        print(f"[RemoteLock] Listening on UDP port {self.port}")

    def _listen(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(1024)
                cmd = json.loads(data.decode())
                self.last_cmd = cmd
                print(f"[RemoteLock] Command from {addr[0]}: {cmd}")
                if self.on_command:
                    self.on_command(cmd, addr)
                # Send ACK
                ack = json.dumps({"status": "ok", "cmd": cmd.get("cmd")}).encode()
                self._sock.sendto(ack, addr)
            except socket.timeout:
                continue
            except json.JSONDecodeError:
                print("[RemoteLock] Invalid JSON received")
            except Exception as e:
                if self._running:
                    print(f"[RemoteLock] Error: {e}")

    def stop(self):
        self._running = False
        if self._sock:
            self._sock.close()
