# Drone AI — Android SDK

## Setup (3 steps)

### 1. Find your PC IP
Run on the PC running the drone system:
```
ipconfig
```
Look for `IPv4 Address` — e.g. `192.168.1.100`

### 2. Set the IP in MainActivity.java
```java
private static final String DRONE_IP = "192.168.1.100";  // ← your PC IP
```

### 3. Open in Android Studio
- File → Open → select `drone_ai_sdk_android/`
- Let Gradle sync
- Run on your phone (same WiFi as PC)

---

## SDK Usage

```java
// Create client
DroneAIClient drone = new DroneAIClient("192.168.1.100");

// Get live tracks with identity labels
drone.getTracks(new DroneAIClient.TrackCallback() {
    @Override public void onSuccess(TracksResponse r) {
        for (Track t : r.tracks) {
            Log.d("DRONE", t.faceLabel);  // "Person (Atharva) - 87%"
        }
    }
    @Override public void onError(String msg) { }
});

// Auto-lock closest person
drone.autoLock(new DroneAIClient.SimpleCallback() {
    @Override public void onSuccess(String r) { /* locked */ }
    @Override public void onError(String e)   { /* no target */ }
});

// Tap-to-lock (pass pixel coords on the 640x480 frame)
drone.lockByTap(320, 240, cb);

// Enable follow mode
drone.setFollow(true, cb);

// Get enrolled identities
drone.getFaces(new DroneAIClient.FacesCallback() {
    @Override public void onSuccess(FacesResponse r) {
        Log.d("DRONE", "Identities: " + r.identities);
        // ["Atharva", "Subodh"]
    }
    @Override public void onError(String e) { }
});

// Video stream URL (load in WebView)
String streamUrl = drone.getVideoStreamUrl();
// → "http://192.168.1.100:8000/stream"
webView.loadUrl(streamUrl);

// Flight commands
drone.takeoff(3.0f, cb);
drone.land(cb);
drone.returnToLaunch(cb);
```

---

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/status` | System state |
| GET | `/tracks` | All tracks + identity labels |
| POST | `/lock` | Lock target (auto/id/tap) |
| POST | `/unlock` | Release lock |
| POST | `/follow` | Enable/disable follow |
| GET | `/faces` | Enrolled identities |
| POST | `/faces/toggle` | Enable/disable face recog |
| DELETE | `/faces/{name}` | Remove identity |
| GET | `/stream` | MJPEG live video |
| GET | `/docs` | Swagger UI (browser) |

---

## Track JSON format

```json
{
  "id": 3,
  "class": "person",
  "bbox": [120, 80, 280, 420],
  "confidence": 0.87,
  "identity": "Atharva",
  "face_conf": 87.3,
  "face_label": "Person (Atharva) - 87%"
}
```

---

## File Structure

```
drone_ai_sdk_android/
  app/src/main/java/com/droneai/
    sdk/
      DroneAIClient.java          ← main SDK class
      models/
        Track.java                ← detected object
        TracksResponse.java       ← /tracks response
        StatusResponse.java       ← /status response
        FacesResponse.java        ← /faces response
        LockRequest.java          ← lock request body
      api/
        DroneApiService.java      ← Retrofit interface
    demo/
      MainActivity.java           ← demo app
  app/src/main/res/layout/
    activity_main.xml             ← demo UI
  app/build.gradle                ← dependencies
  AndroidManifest.xml             ← permissions
```
