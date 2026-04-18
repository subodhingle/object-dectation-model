# key.md — Complete Command Reference

---

## 1. Startup Sequence (prompts shown at launch)

```
.\venv\Scripts\python.exe drone_ai_system\main.py
```

### Prompt 1 — Camera selection
```
  Scanning cameras (0-9)...
  1. Camera ID 0  (1280x720)
  2. ESP32-CAM / RTSP URL

Enter choice [1-2] (default=1):
```
- Enter `1` — use USB webcam (Camera ID 0)
- Enter `2` — enter a URL like `rtsp://192.168.1.100/stream`

### Prompt 2 — Target group
```
  1. Person            classes: [0, 1]
  2. Vehicle           classes: [3, 4, 5, 8]
  3. Two-Wheeler       classes: [2, 6, 7, 9]
  4. Anti-Drone        classes: all  <- optical+threat
  5. All Objects       classes: all

Enter choice [1-5] (default=1):
```

### Prompt 3 — LiDAR
```
  1. LiDAR connected  (MAVLink/serial)
  2. No LiDAR         (bbox area proxy)

Enter [1-2] (default=2):
```

### Prompt 4 — Drone backend (only if TEST_MODE=False)
```
  1. MAVLink  (ArduCopter/Mission Planner)
  2. AirSim   (simulator)
  3. DJI      (UDP bridge)
  4. Sim      (software only)
  5. Skip     (vision only)

Choose backend [1-5] (default=5):
```
- If `3` (DJI): enter bridge IP:port e.g. `192.168.1.100:8889`

---

## 2. Keyboard Shortcuts (while program is running)

| Key | Action | Requires |
|-----|--------|----------|
| `Q` | Quit program | — |
| `F` | Toggle follow mode ON/OFF | — |
| `R` | Unlock target + reset PID + reset Kalman | — |
| `O` | Toggle online learning ON/OFF | — |
| `V` | Start/stop session recording (MP4 + JSON) | — |
| `P` | Toggle profiler timing overlay | — |
| `T` | Arm + takeoff to configured altitude | Drone connected |
| `L` | Land | Drone connected |
| `H` | Return to launch (RTL) | Drone connected |
| `G` | Switch to GUIDED mode | Drone connected |
| Mouse click | Click-to-lock: lock onto clicked object | — |

---

## 3. Run Scripts

### Main system
```
.\venv\Scripts\python.exe drone_ai_system\main.py
```

### Remote telemetry + control client
```
.\venv\Scripts\python.exe drone_ai_system\utils\remote_client.py
.\venv\Scripts\python.exe drone_ai_system\utils\remote_client.py --host 127.0.0.1
.\venv\Scripts\python.exe drone_ai_system\utils\remote_client.py --host 192.168.1.100 --port 9000
```

### Mission Planner bridge (unified dashboard)
```
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py --mavlink COM3
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py --mavlink udp:127.0.0.1:14550
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py --mavlink udp:127.0.0.1:14551
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py --no-mavlink
.\venv\Scripts\python.exe drone_ai_system\utils\mp_bridge.py --drone-ip 192.168.1.100 --drone-port 9000
```

### VisDrone model training (2-phase fine-tuning)
```
.\venv\Scripts\python.exe drone_ai_system\train.py
```

### Generate oscillation graph
```
.\venv\Scripts\python.exe drone_ai_system\plot_oscillation.py
```

### Generate latency graph
```
.\venv\Scripts\python.exe drone_ai_system\plot_latency.py
```

### SDK usage examples
```
.\venv\Scripts\python.exe drone_ai_system\sdk\example_usage.py
```

### Camera test
```
.\venv\Scripts\python.exe drone_ai_system\tests\test_camera.py
```

### Lock pipeline test
```
.\venv\Scripts\python.exe drone_ai_system\tests\test_lock_pipeline.py
```

---

## 4. Remote Client Commands (interactive terminal)

Run `remote_client.py` then type these at the `>` prompt:

| Command | Action |
|---------|--------|
| `lock` | Auto-lock onto closest target |
| `lock <id>` | Lock onto specific track ID |
| `unlock` | Release current lock |
| `follow on` | Enable follow mode |
| `follow off` | Disable follow mode |
| `group Person` | Track pedestrians/people only |
| `group Vehicle` | Track cars/vans/trucks/buses |
| `group Two-Wheeler` | Track bicycles/motorcycles |
| `group Anti-Drone` | Optical flow tracking mode |
| `group All Objects` | Detect everything |
| `status` | Get current system status |
| `subscribe` | Subscribe to live telemetry stream |
| `quit` | Exit client |

---

## 5. Mission Planner Bridge Commands (interactive terminal)

Run `mp_bridge.py` then type these at the `>` prompt:

| Command | Action |
|---------|--------|
| `lock` | Auto-lock onto closest target |
| `lock <id>` | Lock onto specific track ID |
| `unlock` | Release current lock |
| `follow on` | Enable follow mode |
| `follow off` | Disable follow mode |
| `group <name>` | Change target class group |
| `mode GUIDED` | Switch FC to GUIDED mode |
| `mode LOITER` | Switch FC to LOITER mode |
| `mode RTL` | Return to launch |
| `mode STABILIZE` | Switch to STABILIZE mode |
| `arm` | Arm drone motors |
| `land` | Land the drone |
| `quit` | Exit bridge |

---

## 6. UDP Commands (port 9000)

Send JSON packets to `<drone-ip>:9000`.

### Python
```python
import socket, json
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
HOST = ("127.0.0.1", 9000)

sock.sendto(json.dumps({"cmd": "subscribe"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "lock"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "lock", "track_id": 2}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "unlock"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "follow", "enabled": True}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "follow", "enabled": False}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "group", "group": "Person"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "group", "group": "Vehicle"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "group", "group": "Anti-Drone"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "group", "group": "All Objects"}).encode(), HOST)
sock.sendto(json.dumps({"cmd": "status"}).encode(), HOST)
```

### cURL / netcat
```bash
echo '{"cmd":"subscribe"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"lock"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"lock","track_id":2}' | nc -u 127.0.0.1 9000
echo '{"cmd":"unlock"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"follow","enabled":true}' | nc -u 127.0.0.1 9000
echo '{"cmd":"follow","enabled":false}' | nc -u 127.0.0.1 9000
echo '{"cmd":"group","group":"Person"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"group","group":"Vehicle"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"group","group":"Anti-Drone"}' | nc -u 127.0.0.1 9000
echo '{"cmd":"status"}' | nc -u 127.0.0.1 9000
```

---

## 7. REST API Commands (port 8000)

Open `http://localhost:8000/docs` for interactive browser UI.

### cURL
```bash
# System
curl http://localhost:8000/
curl http://localhost:8000/status
curl http://localhost:8000/telemetry
curl http://localhost:8000/tracks
curl http://localhost:8000/stream          # open in browser for live video

# Lock
curl -X POST http://localhost:8000/lock
curl -X POST http://localhost:8000/lock    -H "Content-Type: application/json" -d '{"track_id":2}'
curl -X POST http://localhost:8000/lock    -H "Content-Type: application/json" -d '{"x":640,"y":360}'
curl -X POST http://localhost:8000/unlock

# Follow
curl -X POST http://localhost:8000/follow  -H "Content-Type: application/json" -d '{"enabled":true}'
curl -X POST http://localhost:8000/follow  -H "Content-Type: application/json" -d '{"enabled":false}'

# Target group
curl -X POST http://localhost:8000/target-group -H "Content-Type: application/json" -d '{"group":"Person"}'
curl -X POST http://localhost:8000/target-group -H "Content-Type: application/json" -d '{"group":"Vehicle"}'
curl -X POST http://localhost:8000/target-group -H "Content-Type: application/json" -d '{"group":"Two-Wheeler"}'
curl -X POST http://localhost:8000/target-group -H "Content-Type: application/json" -d '{"group":"Anti-Drone"}'
curl -X POST http://localhost:8000/target-group -H "Content-Type: application/json" -d '{"group":"All Objects"}'

# Velocity (requires drone connected)
curl -X POST http://localhost:8000/velocity -H "Content-Type: application/json" -d '{"vx":1.0,"vy":0.0,"vz":0.0,"yaw_rate":0.0}'

# Flight (requires drone connected)
curl -X POST http://localhost:8000/takeoff  -H "Content-Type: application/json" -d '{"altitude":3.0}'
curl -X POST http://localhost:8000/land
curl -X POST http://localhost:8000/rtl
curl -X POST http://localhost:8000/mode     -H "Content-Type: application/json" -d '{"mode":"GUIDED"}'
curl -X POST http://localhost:8000/mode     -H "Content-Type: application/json" -d '{"mode":"LOITER"}'
curl -X POST http://localhost:8000/mode     -H "Content-Type: application/json" -d '{"mode":"RTL"}'

# Online learning
curl -X POST http://localhost:8000/online-learning -H "Content-Type: application/json" -d '{"enabled":true}'
curl -X POST http://localhost:8000/online-learning -H "Content-Type: application/json" -d '{"enabled":false}'
curl http://localhost:8000/online-learning/status
```

---

## 8. SDK Commands (Python)

```python
from drone_ai_system.sdk.drone_sdk import DroneSDK

# Create SDK with any backend
sdk = DroneSDK("mavlink", connection="udp:127.0.0.1:14551")
sdk = DroneSDK("mavlink", connection="COM3", baud=57600)
sdk = DroneSDK("mavlink", connection="/dev/ttyUSB0", baud=921600)
sdk = DroneSDK("airsim")
sdk = DroneSDK("dji", connection="192.168.1.100:8889")
sdk = DroneSDK("sim")

# Lifecycle
sdk.connect()
sdk.disconnect()

# Motors
sdk.arm()
sdk.disarm()

# Flight
sdk.takeoff(altitude=3.0)
sdk.land()
sdk.return_to_launch()
sdk.set_mode("GUIDED")
sdk.set_mode("LOITER")
sdk.set_mode("RTL")
sdk.set_mode("STABILIZE")

# Movement
sdk.send_velocity(vx=1.0, vy=0.0, vz=0.0, yaw_rate=0.0)
sdk.send_velocity(vx=0.0, vy=0.0, vz=0.0, yaw_rate=0.3)  # rotate
sdk.send_velocity(vx=0.0, vy=0.0, vz=-0.5, yaw_rate=0.0) # ascend
sdk.send_position(lat=18.5204, lon=73.8567, alt=10.0)
sdk.hover()   # stop all movement

# Telemetry
state = sdk.get_state()
telem = sdk.get_telemetry()
print(sdk)   # quick status string
```

---

## 9. Install Commands

### Install all dependencies
```
.\venv\Scripts\pip.exe install -r drone_ai_system\requirements.txt
```

### Install individual packages
```
.\venv\Scripts\pip.exe install lapx
.\venv\Scripts\pip.exe install fastapi uvicorn[standard]
.\venv\Scripts\pip.exe install onnx onnxruntime-gpu
.\venv\Scripts\pip.exe install pymavlink
.\venv\Scripts\pip.exe install airsim
.\venv\Scripts\pip.exe install pyserial
```

### Download NanoDet model
```
.\venv\Scripts\python.exe -c "import urllib.request; urllib.request.urlretrieve('https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m_416.onnx', 'nanodet-plus-m_416.onnx'); print('Done')"
```

---

## 10. Git Commands

### Push to main repo
```
git add .
git commit -m "your message"
git push origin main
```

### Push to SDK repo
```
cd sdk_repo
git add .
git commit -m "your message"
git push origin main
```

---

## 11. Settings Quick Reference (config/settings.py)

| Setting | Default | Change to |
|---------|---------|-----------|
| `CAMERA_SOURCE` | `1` | `0` for first USB cam |
| `DETECTOR_BACKEND` | `"yolo"` | `"nanodet"` for lighter model |
| `YOLO_MODEL` | `"yolov8s.pt"` | path to `best.pt` after training |
| `CONFIDENCE_THRESHOLD` | `0.35` | lower = more detections |
| `DEVICE` | `"cuda"` | `"cpu"` if no GPU |
| `MIN_HITS` | `2` | `3` for more stable tracks |
| `MAX_AGE` | `30` | frames before track deleted |
| `LIDAR_ENABLED` | `False` | `True` if LiDAR connected |
| `LIDAR_TARGET_DIST` | `2.0` | desired follow distance (m) |
| `TEST_MODE` | `True` | `False` for real drone |
| `MAVLINK_CONNECTION` | `"udp:127.0.0.1:14551"` | `"COM3"` for serial |
| `TAKEOFF_ALTITUDE` | `5` | metres |
| `SWARM_ENABLED` | `False` | `True` for multi-drone |

---

## 12. Target Groups

| Name | Class IDs | Detects |
|------|-----------|---------|
| `Person` | 0, 1 | pedestrian, people |
| `Vehicle` | 3, 4, 5, 8 | car, van, truck, bus |
| `Two-Wheeler` | 2, 6, 7, 9 | bicycle, tricycle, awning-tricycle, motor |
| `Anti-Drone` | all | all + optical flow + threat assessment |
| `All Objects` | all | everything YOLO detects |

---

## 13. MAVLink Connection Strings

| Connection | String |
|-----------|--------|
| Mission Planner UDP relay | `udp:127.0.0.1:14551` |
| Direct UDP | `udp:127.0.0.1:14550` |
| USB serial (Windows) | `COM3` |
| USB serial (Linux) | `/dev/ttyUSB0` |
| Companion computer | `/dev/ttyAMA0` |
| TCP | `tcp:127.0.0.1:5760` |
| SITL | `udp:127.0.0.1:14550` |
