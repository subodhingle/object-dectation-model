"""
Drone AI REST API Server
=========================
Run this on the drone's companion computer (Raspberry Pi, Jetson Nano, etc.)
Anyone on the same network can control the drone via HTTP.

Start:
    python -m drone_ai_system.api.server
    or
    uvicorn drone_ai_system.api.server:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                    health check
    GET  /status              full system status
    GET  /telemetry           live drone telemetry
    GET  /tracks              current detected objects
    POST /lock                lock onto a target
    POST /unlock              release lock
    POST /follow              enable/disable follow mode
    POST /velocity            send manual velocity command
    POST /takeoff             arm and takeoff
    POST /land                land
    POST /rtl                 return to launch
    POST /mode                set flight mode
    POST /online-learning     enable/disable online training
    GET  /stream              MJPEG video stream (browser viewable)
"""
import cv2
import time
import threading
import numpy as np
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel


# ── Shared state (set by DroneAISystem when it starts) ────────────────────────
_system = None   # DroneAISystem instance

def register_system(system):
    """Call this from main.py to wire the API to the running system."""
    global _system
    _system = system


def _require_system():
    if _system is None:
        raise HTTPException(503, "Drone system not running")
    return _system


# ── Request models ────────────────────────────────────────────────────────────
class LockRequest(BaseModel):
    track_id: Optional[int] = None   # None = auto-lock closest
    x: Optional[int] = None          # click-to-lock pixel coords
    y: Optional[int] = None

class FollowRequest(BaseModel):
    enabled: bool

class VelocityRequest(BaseModel):
    vx:       float = 0.0   # forward m/s
    vy:       float = 0.0   # right m/s
    vz:       float = 0.0   # down m/s
    yaw_rate: float = 0.0   # rad/s

class TakeoffRequest(BaseModel):
    altitude: float = 3.0

class ModeRequest(BaseModel):
    mode: str   # e.g. "GUIDED", "LOITER", "RTL"

class OnlineLearningRequest(BaseModel):
    enabled: bool

class TargetGroupRequest(BaseModel):
    group: str   # "Person", "Vehicle", "Two-Wheeler", "Anti-Drone", "All Objects"

class FaceToggleRequest(BaseModel):
    enabled: bool

class FaceEnrollRequest(BaseModel):
    name: str    # identity label e.g. "Atharva"


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Drone AI API",
    description="Universal REST API for AI-based autonomous drone control",
    version="1.0.0",
)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["System"])
def root():
    return {
        "status": "online",
        "service": "Drone AI API",
        "version": "1.0.0",
        "docs": "/docs",
    }


# ── System status ─────────────────────────────────────────────────────────────
@app.get("/status", tags=["System"])
def get_status():
    sys = _require_system()
    ot  = sys._online_trainer.get_status()
    return {
        "running":          sys.running,
        "mavlink_enabled":  sys.mavlink_enabled,
        "follow_enabled":   sys.follow_engine.enabled,
        "follow_status":    sys.follow_engine.status,
        "follow_direction": sys.follow_engine.direction,
        "locked_track_id":  sys._lock_system.locked_track_id,
        "target_group":     sys._lock_system.target_group,
        "online_learning":  sys._online_learning,
        "online_trainer":   ot,
        "velocities": {
            "yaw":  round(sys.follow_engine.velocities[0], 3),
            "fwd":  round(sys.follow_engine.velocities[1], 3),
            "vert": round(sys.follow_engine.velocities[2], 3),
        },
    }


# ── Telemetry ─────────────────────────────────────────────────────────────────
@app.get("/telemetry", tags=["Telemetry"])
def get_telemetry():
    sys = _require_system()
    if sys.mavlink_enabled and sys._sdk:
        return sys._sdk.get_telemetry()
    return {"error": "No drone connected", "hint": "Connect via /mode or start with MAVLink"}


# ── Tracks ────────────────────────────────────────────────────────────────────
@app.get("/tracks", tags=["Detection"])
def get_tracks():
    sys = _require_system()
    with sys._lock:
        tracks = list(sys._last_tracks)
    return {
        "count":  len(tracks),
        "locked": sys._lock_system.locked_track_id,
        "tracks": [
            {
                "id":         t["track_id"],
                "class":      t.get("class_name", t.get("class")),
                "bbox":       list(t["bbox"]),
                "confidence": round(t.get("conf", 0.0), 3),
                "identity":   t.get("identity", None),
                "face_conf":  t.get("face_conf", None),
                "face_label": t.get("face_label", None),
            }
            for t in tracks
        ],
    }


# ── Lock / unlock ─────────────────────────────────────────────────────────────
@app.post("/lock", tags=["Control"])
def lock_target(req: LockRequest):
    sys = _require_system()
    with sys._lock:
        tracks = list(sys._last_tracks)

    if req.track_id is not None:
        # Lock specific ID
        exists = any(t["track_id"] == req.track_id for t in tracks)
        if not exists:
            raise HTTPException(404, f"Track ID {req.track_id} not found in current frame")
        sys._lock_system.lock(req.track_id)
        return {"locked": req.track_id}

    elif req.x is not None and req.y is not None:
        # Click-to-lock
        tid = sys._lock_system.click_lock(tracks, req.x, req.y)
        if tid is None:
            raise HTTPException(404, "No track found at that position")
        return {"locked": tid}

    else:
        # Auto-lock closest to center
        tid = sys._lock_system.auto_lock(tracks, sys._cam_w, sys._cam_h)
        if tid is None:
            raise HTTPException(404, "No tracks available to lock")
        sys._lock_system.lock(tid)
        return {"locked": tid}


@app.post("/unlock", tags=["Control"])
def unlock():
    sys = _require_system()
    sys._lock_system.unlock()
    sys._kalman.reset()
    return {"status": "unlocked"}


# ── Target group ──────────────────────────────────────────────────────────────
@app.post("/target-group", tags=["Control"])
def set_target_group(req: TargetGroupRequest):
    sys = _require_system()
    from detection.target_classes import TARGET_GROUPS
    if req.group not in TARGET_GROUPS:
        raise HTTPException(400, f"Unknown group. Valid: {list(TARGET_GROUPS.keys())}")
    sys._lock_system.select_target_group(req.group)
    return {"group": req.group}


# ── Follow ────────────────────────────────────────────────────────────────────
@app.post("/follow", tags=["Control"])
def set_follow(req: FollowRequest):
    sys = _require_system()
    if req.enabled != sys.follow_engine.enabled:
        sys.follow_engine.toggle()
    return {"follow_enabled": sys.follow_engine.enabled}


# ── Manual velocity ───────────────────────────────────────────────────────────
@app.post("/velocity", tags=["Control"])
def send_velocity(req: VelocityRequest):
    sys = _require_system()
    if not sys.mavlink_enabled or not sys._sdk:
        raise HTTPException(503, "No drone connected")
    sys._sdk.send_velocity(req.vx, req.vy, req.vz, req.yaw_rate)
    return {"vx": req.vx, "vy": req.vy, "vz": req.vz, "yaw_rate": req.yaw_rate}


# ── Flight commands ───────────────────────────────────────────────────────────
@app.post("/takeoff", tags=["Flight"])
def takeoff(req: TakeoffRequest):
    sys = _require_system()
    if not sys.mavlink_enabled or not sys._sdk:
        raise HTTPException(503, "No drone connected")
    sys._sdk.takeoff(req.altitude)
    return {"status": "takeoff", "altitude": req.altitude}


@app.post("/land", tags=["Flight"])
def land():
    sys = _require_system()
    if not sys.mavlink_enabled or not sys._sdk:
        raise HTTPException(503, "No drone connected")
    sys._sdk.land()
    return {"status": "landing"}


@app.post("/rtl", tags=["Flight"])
def return_to_launch():
    sys = _require_system()
    if not sys.mavlink_enabled or not sys._sdk:
        raise HTTPException(503, "No drone connected")
    sys._sdk.return_to_launch()
    return {"status": "rtl"}


@app.post("/mode", tags=["Flight"])
def set_mode(req: ModeRequest):
    sys = _require_system()
    if not sys.mavlink_enabled or not sys._sdk:
        raise HTTPException(503, "No drone connected")
    sys._sdk.set_mode(req.mode)
    return {"mode": req.mode}


# ── Online learning ───────────────────────────────────────────────────────────
@app.post("/online-learning", tags=["Training"])
def set_online_learning(req: OnlineLearningRequest):
    sys = _require_system()
    if req.enabled and not sys._online_learning:
        sys._online_learning = True
        sys._online_trainer.start()
    elif not req.enabled and sys._online_learning:
        sys._online_learning = False
        sys._online_trainer.stop()
    return {
        "online_learning": sys._online_learning,
        "stats": sys._online_trainer.get_status(),
    }


@app.get("/online-learning/status", tags=["Training"])
def online_learning_status():
    sys = _require_system()
    return {
        "enabled": sys._online_learning,
        **sys._online_trainer.get_status(),
    }


# ── Face Recognition ─────────────────────────────────────────────────────────
@app.get("/faces", tags=["Face Recognition"])
def get_faces():
    """List all enrolled identities."""
    sys = _require_system()
    ids = sys._face_pipeline.list_identities()
    counts = {name: sum(1 for n in sys._face_pipeline.db._names if n == name)
              for name in ids}
    return {
        "enabled":    sys._face_pipeline.enabled,
        "identities": ids,
        "counts":     counts,
        "total_embeddings": sys._face_pipeline.db.embedding_count,
    }


@app.post("/faces/toggle", tags=["Face Recognition"])
def toggle_face_recog(req: FaceToggleRequest):
    """Enable or disable face recognition."""
    sys = _require_system()
    if req.enabled != sys._face_pipeline.enabled:
        sys._face_pipeline.toggle()
    return {"face_recog_enabled": sys._face_pipeline.enabled}


@app.delete("/faces/{name}", tags=["Face Recognition"])
def delete_face(name: str):
    """Remove an enrolled identity by name."""
    sys = _require_system()
    ids = sys._face_pipeline.list_identities()
    if name not in ids:
        raise HTTPException(404, f"Identity '{name}' not found")
    sys._face_pipeline.remove_identity(name)
    return {"removed": name, "remaining": sys._face_pipeline.list_identities()}


@app.get("/faces/status", tags=["Face Recognition"])
def face_status():
    """Current face recognition status and last recognised identities."""
    sys = _require_system()
    with sys._lock:
        tracks = list(sys._last_tracks)
    recognised = [
        {"track_id": t["track_id"], "identity": t["identity"],
         "face_conf": t["face_conf"], "face_label": t["face_label"]}
        for t in tracks
        if t.get("identity") and t["identity"] != "Unknown"
    ]
    return {
        "enabled":     sys._face_pipeline.enabled,
        "identities":  sys._face_pipeline.list_identities(),
        "recognised":  recognised,
    }


# ── MJPEG video stream ────────────────────────────────────────────────────────
def _frame_generator():
    """Yields MJPEG frames from the live camera with identity labels."""
    sys = _system
    if sys is None:
        return
    while True:
        ret, frame = sys.video_stream.read()
        if not ret or frame is None:
            time.sleep(0.033)
            continue
        with sys._lock:
            tracks = list(sys._last_tracks)
        locked = sys._lock_system.get_locked_track(tracks)
        for t in tracks:
            x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
            is_locked = locked and t["track_id"] == locked["track_id"]
            identity  = t.get("identity")
            label     = t.get("face_label") or t.get("class_name", "?")

            # Box colour: gold=locked known, green=known, cyan=unknown person, grey=other
            if is_locked:
                col = (0, 215, 255)   # gold
            elif identity and identity != "Unknown":
                col = (71, 255, 105)  # green
            else:
                col = (100, 100, 100) # grey

            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")
        time.sleep(0.033)


@app.get("/stream", tags=["Video"])
def video_stream():
    """MJPEG stream — open in browser: http://<drone-ip>:8000/stream"""
    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ── Run standalone ────────────────────────────────────────────────────────────
def start_api_server(system, host: str = "0.0.0.0", port: int = 8000):
    """Start the API server in a background thread."""
    import uvicorn
    register_system(system)
    config = uvicorn.Config(app, host=host, port=port,
                            log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True, name="APIServer")
    t.start()
    print(f"[API] Server running → http://{host}:{port}")
    print(f"[API] Docs          → http://{host}:{port}/docs")
    print(f"[API] Video stream  → http://{host}:{port}/stream")
    return server
