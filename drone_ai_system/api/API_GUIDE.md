# Drone AI REST API — Usage Guide

The API starts automatically when you run the drone system.
No extra setup needed — just run `main.py` and the API is live.

---

## Access the API

| URL | What it does |
|-----|-------------|
| `http://<drone-ip>:8000/docs` | Interactive browser UI — try every endpoint |
| `http://<drone-ip>:8000/stream` | Live video feed — open in any browser |
| `http://<drone-ip>:8000/status` | Full system status |

Replace `<drone-ip>` with:
- `localhost` or `127.0.0.1` — if calling from the same machine
- Your PC's IP (e.g. `192.168.1.100`) — if calling from another device on the same WiFi

---

## All Endpoints

### System

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/status` | Full system status (follow, lock, velocities, online learning) |
| GET | `/telemetry` | Live drone telemetry (battery, GPS, altitude, attitude) |

### Detection

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/tracks` | All currently detected objects with IDs and bboxes |

### Control

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/lock` | Lock onto a target |
| POST | `/unlock` | Release current lock |
| POST | `/follow` | Enable or disable follow mode |
| POST | `/target-group` | Change what class to detect (Person, Vehicle, etc.) |
| POST | `/velocity` | Send manual velocity command |

### Flight (requires drone connected)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/takeoff` | Arm and takeoff to altitude |
| POST | `/land` | Land the drone |
| POST | `/rtl` | Return to launch |
| POST | `/mode` | Set flight mode (GUIDED, LOITER, etc.) |

### Training

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/online-learning` | Enable or disable live training |
| GET | `/online-learning/status` | Training stats (samples collected, runs done) |

### Video

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/stream` | MJPEG live video stream |

---

## Examples

### Python

```python
import requests

BASE = "http://localhost:8000"

# 1. Check system is running
r = requests.get(f"{BASE}/")
print(r.json())
# {"status": "online", "service": "Drone AI API", ...}

# 2. See what's being detected
r = requests.get(f"{BASE}/tracks")
print(r.json())
# {"count": 2, "locked": null, "tracks": [
#   {"id": 1, "class": "person", "bbox": [100, 150, 300, 500], "confidence": 0.87},
#   {"id": 2, "class": "person", "bbox": [600, 200, 800, 550], "confidence": 0.91}
# ]}

# 3. Auto-lock onto closest target
r = requests.post(f"{BASE}/lock")
print(r.json())
# {"locked": 1}

# 4. Lock onto a specific track ID
r = requests.post(f"{BASE}/lock", json={"track_id": 2})

# 5. Lock by clicking a pixel position
r = requests.post(f"{BASE}/lock", json={"x": 640, "y": 360})

# 6. Enable follow mode
r = requests.post(f"{BASE}/follow", json={"enabled": True})

# 7. Disable follow mode
r = requests.post(f"{BASE}/follow", json={"enabled": False})

# 8. Unlock
r = requests.post(f"{BASE}/unlock")

# 9. Change target class
r = requests.post(f"{BASE}/target-group", json={"group": "Vehicle"})
# Valid groups: "Person", "Vehicle", "Two-Wheeler", "Anti-Drone", "All Objects"

# 10. Get telemetry
r = requests.get(f"{BASE}/telemetry")
t = r.json()
print(f"Alt: {t['alt_rel']}m  Battery: {t['battery_pct']}%  Mode: {t['mode']}")

# 11. Takeoff (requires drone connected)
r = requests.post(f"{BASE}/takeoff", json={"altitude": 3.0})

# 12. Send manual velocity
r = requests.post(f"{BASE}/velocity", json={
    "vx": 1.0,      # forward 1 m/s
    "vy": 0.0,      # no lateral
    "vz": 0.0,      # no vertical
    "yaw_rate": 0.1 # slow clockwise rotation
})

# 13. Land
r = requests.post(f"{BASE}/land")

# 14. Enable online learning
r = requests.post(f"{BASE}/online-learning", json={"enabled": True})
print(r.json())
# {"online_learning": true, "stats": {"collected": 0, "trained_runs": 0, ...}}

# 15. Check training progress
r = requests.get(f"{BASE}/online-learning/status")
print(r.json())
# {"enabled": true, "collected": 150, "trained_runs": 1, "next_train_in": 150, ...}
```

---

### JavaScript / Node.js

```javascript
const BASE = "http://localhost:8000";

// Get all tracks
const res = await fetch(`${BASE}/tracks`);
const data = await res.json();
console.log(data.tracks);

// Lock onto closest target
await fetch(`${BASE}/lock`, { method: "POST" });

// Enable follow
await fetch(`${BASE}/follow`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ enabled: true })
});

// Show live video in an <img> tag
document.getElementById("feed").src = `${BASE}/stream`;
```

---

### cURL (terminal)

```bash
# Health check
curl http://localhost:8000/

# Get tracks
curl http://localhost:8000/tracks

# Auto-lock
curl -X POST http://localhost:8000/lock

# Lock specific ID
curl -X POST http://localhost:8000/lock \
     -H "Content-Type: application/json" \
     -d '{"track_id": 2}'

# Enable follow
curl -X POST http://localhost:8000/follow \
     -H "Content-Type: application/json" \
     -d '{"enabled": true}'

# Takeoff to 5 metres
curl -X POST http://localhost:8000/takeoff \
     -H "Content-Type: application/json" \
     -d '{"altitude": 5.0}'

# Send velocity (forward 1 m/s)
curl -X POST http://localhost:8000/velocity \
     -H "Content-Type: application/json" \
     -d '{"vx": 1.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0}'

# Land
curl -X POST http://localhost:8000/land

# Enable online learning
curl -X POST http://localhost:8000/online-learning \
     -H "Content-Type: application/json" \
     -d '{"enabled": true}'
```

---

### Live Video Stream

Open in any browser:
```
http://localhost:8000/stream
```

Embed in a web page:
```html
<img src="http://192.168.1.100:8000/stream" width="1280" height="720" />
```

The stream shows the live camera feed with detection boxes and track IDs overlaid.

---

## Status Response Reference

`GET /status` returns:

```json
{
  "running": true,
  "mavlink_enabled": false,
  "follow_enabled": true,
  "follow_status": "FOLLOWING",
  "follow_direction": "RIGHT",
  "locked_track_id": 1,
  "target_group": "Person",
  "online_learning": false,
  "online_trainer": {
    "running": false,
    "training": false,
    "collected": 0,
    "trained_runs": 0,
    "new_pending": 0,
    "next_train_in": 300,
    "last_metrics": {}
  },
  "velocities": {
    "yaw": 0.12,
    "fwd": 0.08,
    "vert": 0.0
  }
}
```

## Tracks Response Reference

`GET /tracks` returns:

```json
{
  "count": 2,
  "locked": 1,
  "tracks": [
    {
      "id": 1,
      "class": "person",
      "bbox": [120, 180, 340, 560],
      "confidence": 0.89
    },
    {
      "id": 2,
      "class": "person",
      "bbox": [640, 200, 820, 580],
      "confidence": 0.76
    }
  ]
}
```

`bbox` format: `[x1, y1, x2, y2]` in pixels (camera resolution, e.g. 1280x720)

---

## Error Responses

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad request (invalid group name, missing field) |
| 404 | Target not found (no tracks, wrong ID) |
| 503 | System not running or drone not connected |

---

## Access from Another Device

The API listens on `0.0.0.0:8000` — accessible from any device on the same network.

1. Find your PC's IP address:
   ```
   ipconfig   (Windows)
   ifconfig   (Linux/Mac)
   ```

2. Use that IP from your phone, tablet, or another PC:
   ```
   http://192.168.1.100:8000/docs
   http://192.168.1.100:8000/stream
   ```

3. If on a drone companion computer (Raspberry Pi / Jetson):
   - The API runs on the drone itself
   - Connect your phone to the drone's WiFi hotspot
   - Access at `http://10.0.0.1:8000` (or whatever the drone's IP is)
