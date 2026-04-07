# Improvement Report — Comparison with sieuwe1/Autonomous-Ai-drone-scripts

## Overview

This report compares our drone AI system against the reference implementation at
`https://github.com/sieuwe1/Autonomous-Ai-drone-scripts` and identifies concrete
improvements we can adopt. The reference system has been flight-tested on real hardware
(Jetson Nano + ArduCopter quadcopter) and contains several battle-tested techniques
we have not yet implemented.

---

## 1. State Machine — MISSING in our system

**What they have:**
The reference uses an explicit finite state machine with four states:

```
TAKEOFF → SEARCH → TRACK → LAND
```

Each state has a clear entry/exit condition and returns the next state as a string.
The main loop is a simple `while True` dispatcher.

**What we have:**
Our system has no state machine. The main loop runs detection and tracking
unconditionally from startup. There is no concept of "searching" vs "tracking",
no automatic takeoff sequence, and no graceful landing on target loss.

**Impact:**
- Without a SEARCH state, when the target leaves frame our drone has no
  structured recovery behavior — it just stops sending velocity commands.
- Without a TAKEOFF state, the drone must be manually armed and put in GUIDED
  mode before running the script.
- Without a LAND state, Q-quit just stops the script without commanding a safe landing.

**Proposed improvement:**
Add a `FlightStateMachine` class with states:
`IDLE → ARMING → TAKEOFF → SEARCH → TRACK → REACQUIRE → LAND`

---

## 2. Moving Average Filter on PID Input — MISSING in our system

**What they have:**
Before feeding error values into the PID, the reference applies a moving average
over the last N samples:

```python
MAX_MA_X_LEN = 5
MAX_MA_Z_LEN = 5
MA_X = collections.deque(maxlen=MAX_MA_X_LEN)
MA_Z = collections.deque(maxlen=MAX_MA_Z_LEN)
```

The averaged value is what the PID sees — not the raw per-frame delta.

**What we have:**
We apply EMA (exponential moving average) on the bbox coordinates and an EMA
on the PID output. However we do NOT apply a moving average on the raw error
signal before it enters the PID. This means the derivative term still sees
some frame-to-frame noise.

**Impact:**
A 5-sample moving average on the error input is simpler and more predictable
than EMA — it has a fixed lag of exactly N/2 frames and completely eliminates
single-frame spikes.

**Proposed improvement:**
Add a `MovingAverageFilter` on `error_x` and `error_dist` before PID compute,
with configurable window size (default 5).

---

## 3. LiDAR "On-Target" Validation — MISSING in our system

**What they have:**
Before using the LiDAR distance reading to compute forward velocity, the reference
checks whether the LiDAR beam is actually pointed at the target:

```python
lidar_on_target = vision.point_in_rectangle(
    image_center,
    person_to_track.Left, person_to_track.Right,
    person_to_track.Top,  person_to_track.Bottom
)
if lidar_dist > 0 and lidar_on_target:
    # use lidar for forward control
```

If the LiDAR is not pointed at the target (e.g. target is off-center), the
forward velocity command is held at its previous value rather than using a
potentially wrong distance reading.

**What we have:**
Our `SensorHub` reads LiDAR distance and passes it to the HUD for display,
but we do NOT validate whether the LiDAR beam is on the target before using
the distance for forward control. We use bounding box area as a distance proxy
instead of LiDAR — which is less accurate.

**Impact:**
When the target is off-center, the LiDAR may be reading background distance
(wall, floor, sky) rather than target distance. Using that value for forward
PID causes incorrect approach/retreat behavior.

**Proposed improvement:**
Add `lidar_on_target` check in `FollowEngine.update()` — only use LiDAR
distance for forward error when `image_center` falls inside the target bbox.
Fall back to bbox-area-based distance estimate otherwise.

---

## 4. `simple_pid` Library — Better than our manual PID

**What they have:**
Uses the battle-tested `simple_pid` Python library:

```python
from simple_pid import PID
pidYaw = PID(P_YAW, I_YAW, D_YAW, setpoint=0)
pidYaw.output_limits = (-MAX_YAW, MAX_YAW)
```

Features: auto output clamping, anti-windup built-in, proper dt handling,
setpoint weighting, and derivative-on-measurement (avoids derivative kick
on setpoint changes).

**What we have:**
A hand-rolled PID with manual dt, manual integral clamp, and a custom
derivative low-pass filter. While functional, it lacks derivative-on-measurement
which causes a spike when the target suddenly appears or jumps position.

**Impact:**
Derivative kick on target acquisition causes a brief overshoot lurch every
time a new target is locked.

**Proposed improvement:**
Replace our `PIDController` class with `simple_pid.PID` or add
derivative-on-measurement mode to our existing implementation.
Install: `pip install simple-pid`

---

## 5. Explicit Search Behavior with Timeout — MISSING in our system

**What they have:**
When the target is lost, the drone enters SEARCH state:
- Stops all movement (`stop_drone()`)
- Waits up to 40 seconds scanning for re-detection
- If target found → returns to TRACK
- If timeout → commands LAND

```python
def search():
    control.stop_drone()
    while time.time() - start < 40:
        detections = detector.get_detections()
        if len(detections) > 0:
            return "track"
    return "land"
```

**What we have:**
When the target is lost, our system:
- Ramps velocity to zero (via loss hysteresis)
- Keeps the spinner animation on HUD
- Waits indefinitely for re-detection
- Never commands a safe landing on timeout

**Impact:**
If the target permanently leaves frame, our drone hovers indefinitely
consuming battery with no recovery action.

**Proposed improvement:**
Add a configurable `SEARCH_TIMEOUT = 30` seconds. After timeout with no
re-detection, transition to LAND state and command `mavlink.land()`.

---

## 6. Debug Data Logger and Plotter — MISSING in our system

**What they have:**
Every PID computation writes to a debug log file:

```python
debug_yaw.write(str(P) + "," + str(I) + "," + str(D) + ","
                + str(error) + "," + str(command) + "\n")
```

A separate `data_plotter.py` script reads these files and plots PID
response curves for tuning analysis.

**What we have:**
Our `Recorder` saves track IDs, bboxes and velocities to JSON, but does NOT
log the raw PID error, P-term, I-term, D-term separately. This makes it
impossible to diagnose which PID component is causing oscillation.

**Impact:**
PID tuning is done blind — we can see the output velocity but not which
term is driving it.

**Proposed improvement:**
Extend `PIDController.compute()` to optionally return a debug dict:
`{"error": e, "p": p_term, "i": i_term, "d": d_term, "output": out}`
Log this to CSV per axis. Add a `plot_pid.py` script using matplotlib.

---

## 7. TF-Luna LiDAR Protocol — Partially different from ours

**What they have:**
TF-Luna uses a 7-byte protocol (not 9-byte like TFmini-S):

```python
bytes_serial = ser.read(7)
if bytes_serial[0] == 0x59 and bytes_serial[1] == 0x59:
    distance = bytes_serial[2] + bytes_serial[3]*256
    strength = bytes_serial[4] + bytes_serial[5]*256
```

Also reads signal strength alongside distance — useful for detecting
low-confidence readings (e.g. glass, fog, dark surfaces).

**What we have:**
Our `SensorHub._read_serial()` uses the 9-byte TFmini-S protocol.
We do not read signal strength.

**Impact:**
If a TF-Luna is used instead of TFmini-S, our serial reader will fail silently.
Low-strength readings (unreliable distance) are used without filtering.

**Proposed improvement:**
Add TF-Luna 7-byte protocol support alongside TFmini-S in `SensorHub`.
Add `lidar_strength` field to `SensorData` and filter out readings
below a minimum strength threshold (e.g. < 100).

---

## 8. Vertical Control — Not implemented in reference, we have it

**What we have (advantage over reference):**
The reference only controls yaw and forward (Z) axes. Vertical (throttle)
control is handled by ArduCopter's altitude hold — the drone is set to a
fixed altitude at takeoff and never adjusts it during tracking.

Our system has a full 3-axis PID including vertical, which allows the drone
to follow a target that moves up/down in frame (e.g. person going up stairs,
target drone changing altitude).

**No change needed** — this is already better in our system.

---

## 9. Multi-Target Tracking — Not in reference, we have it

**What we have (advantage over reference):**
The reference tracks only `detections[0]` — the first detection returned
by the model, with no persistent ID. If a second person walks in front,
the drone switches target immediately.

Our DeepSORT tracker maintains persistent IDs across frames and the
`TargetLockSystem` keeps lock on a specific ID even when other objects
are detected.

**No change needed** — this is already better in our system.

---

## Summary Table

| Feature | Reference | Our System | Action |
|---------|-----------|------------|--------|
| State machine (takeoff/search/track/land) | YES | NO | **Add** |
| Moving average on PID error input | YES (N=5) | NO | **Add** |
| LiDAR on-target validation | YES | NO | **Add** |
| `simple_pid` / derivative-on-measurement | YES | Partial | **Improve** |
| Search timeout → auto land | YES (40s) | NO | **Add** |
| Per-axis PID debug logger + plotter | YES | Partial | **Add** |
| TF-Luna 7-byte protocol + signal strength | YES | NO | **Add** |
| 3-axis control (yaw + fwd + vertical) | NO | YES | Keep |
| Multi-target tracking with persistent IDs | NO | YES | Keep |
| GPU inference (YOLO/NanoDet FP16) | NO (Jetson TRT) | YES | Keep |
| Optical flow fallback | NO | YES | Keep |
| Kalman bbox smoothing | NO | YES | Keep |
| Session recording | NO | YES | Keep |

---

## Priority Order for Implementation

1. **State machine** — highest safety impact, prevents indefinite hover on target loss
2. **Search timeout → auto land** — directly tied to state machine
3. **LiDAR on-target validation** — improves forward control accuracy significantly
4. **Moving average on error input** — simple 5-line change, measurable oscillation reduction
5. **PID debug logger + plotter** — enables data-driven tuning
6. **TF-Luna protocol support** — hardware compatibility
7. **Derivative-on-measurement** — polish, reduces lock-acquisition lurch
