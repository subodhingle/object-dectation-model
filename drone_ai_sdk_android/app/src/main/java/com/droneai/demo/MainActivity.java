package com.droneai.demo;

import android.os.Bundle;
import android.os.Handler;
import android.view.MotionEvent;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import com.droneai.sdk.DroneAIClient;
import com.droneai.sdk.models.Track;
import com.droneai.sdk.models.TracksResponse;

/**
 * Demo Activity — shows live video + face recognition labels + controls
 *
 * Layout: activity_main.xml (see res/layout/)
 */
public class MainActivity extends AppCompatActivity {

    private static final String TAG      = "DroneAI";
    private static final String DRONE_IP = "192.168.1.100";  // ← change to your PC IP
    private static final int    POLL_MS  = 500;               // poll tracks every 500ms

    private DroneAIClient drone;
    private Handler       pollHandler;
    private Runnable      pollRunnable;

    // UI
    private WebView  videoView;
    private TextView tvStatus;
    private TextView tvTracks;
    private Button   btnLock;
    private Button   btnUnlock;
    private Button   btnFollow;
    private Button   btnLand;

    private boolean followEnabled = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // Init SDK
        drone = new DroneAIClient(DRONE_IP);

        // Bind views
        videoView = findViewById(R.id.videoView);
        tvStatus  = findViewById(R.id.tvStatus);
        tvTracks  = findViewById(R.id.tvTracks);
        btnLock   = findViewById(R.id.btnLock);
        btnUnlock = findViewById(R.id.btnUnlock);
        btnFollow = findViewById(R.id.btnFollow);
        btnLand   = findViewById(R.id.btnLand);

        setupVideoStream();
        setupButtons();
        startPolling();
    }

    // ── Video stream ──────────────────────────────────────────────────────────

    private void setupVideoStream() {
        WebSettings ws = videoView.getSettings();
        ws.setJavaScriptEnabled(false);
        ws.setLoadWithOverviewMode(true);
        ws.setUseWideViewPort(true);

        // Load MJPEG stream — shows live video with identity labels
        videoView.loadUrl(drone.getVideoStreamUrl());

        // Tap-to-lock: convert touch coords to video frame coords
        videoView.setOnTouchListener((v, event) -> {
            if (event.getAction() == MotionEvent.ACTION_DOWN) {
                // Scale touch position to 640x480 frame
                float scaleX = 640f / v.getWidth();
                float scaleY = 480f / v.getHeight();
                int fx = (int)(event.getX() * scaleX);
                int fy = (int)(event.getY() * scaleY);

                drone.lockByTap(fx, fy, new DroneAIClient.SimpleCallback() {
                    @Override public void onSuccess(String result) {
                        toast("Locked!");
                    }
                    @Override public void onError(String msg) {
                        toast("No target at that position");
                    }
                });
            }
            return true;
        });
    }

    // ── Buttons ───────────────────────────────────────────────────────────────

    private void setupButtons() {

        btnLock.setOnClickListener(v ->
            drone.autoLock(new DroneAIClient.SimpleCallback() {
                @Override public void onSuccess(String r) { toast("Auto-locked!"); }
                @Override public void onError(String e)   { toast("No target: " + e); }
            })
        );

        btnUnlock.setOnClickListener(v ->
            drone.unlock(new DroneAIClient.SimpleCallback() {
                @Override public void onSuccess(String r) { toast("Unlocked"); }
                @Override public void onError(String e)   { toast("Error: " + e); }
            })
        );

        btnFollow.setOnClickListener(v -> {
            followEnabled = !followEnabled;
            drone.setFollow(followEnabled, new DroneAIClient.SimpleCallback() {
                @Override public void onSuccess(String r) {
                    btnFollow.setText(followEnabled ? "FOLLOW: ON" : "FOLLOW: OFF");
                    toast("Follow " + (followEnabled ? "enabled" : "disabled"));
                }
                @Override public void onError(String e) { toast("Error: " + e); }
            });
        });

        btnLand.setOnClickListener(v ->
            drone.land(new DroneAIClient.SimpleCallback() {
                @Override public void onSuccess(String r) { toast("Landing..."); }
                @Override public void onError(String e)   { toast("Error: " + e); }
            })
        );
    }

    // ── Track polling ─────────────────────────────────────────────────────────

    private void startPolling() {
        pollHandler  = new Handler();
        pollRunnable = new Runnable() {
            @Override public void run() {
                drone.getTracks(new DroneAIClient.TrackCallback() {
                    @Override
                    public void onSuccess(TracksResponse response) {
                        updateTrackDisplay(response);
                    }
                    @Override
                    public void onError(String msg) {
                        tvStatus.setText("Disconnected: " + msg);
                    }
                });
                pollHandler.postDelayed(this, POLL_MS);
            }
        };
        pollHandler.post(pollRunnable);
    }

    private void updateTrackDisplay(TracksResponse response) {
        StringBuilder sb = new StringBuilder();
        sb.append("Tracks: ").append(response.count).append("\n");

        if (response.tracks != null) {
            for (Track t : response.tracks) {
                boolean isLocked = response.lockedTrackId != null
                                && t.trackId == response.lockedTrackId;
                String prefix = isLocked ? "► " : "  ";

                if (t.isPerson() && t.identity != null) {
                    // Show identity label for persons
                    sb.append(prefix)
                      .append(t.faceLabel != null ? t.faceLabel : t.identity)
                      .append(isLocked ? " [LOCKED]" : "")
                      .append("\n");
                } else {
                    sb.append(prefix)
                      .append(t.className).append(" #").append(t.trackId)
                      .append(String.format(" %.0f%%", t.confidence * 100))
                      .append(isLocked ? " [LOCKED]" : "")
                      .append("\n");
                }
            }
        }

        tvTracks.setText(sb.toString());

        // Status line
        Track locked = response.getLockedTrack();
        if (locked != null) {
            String label = locked.isKnownPerson()
                ? "Tracking: " + locked.identity
                : "Tracking: " + locked.className + " #" + locked.trackId;
            tvStatus.setText(label);
        } else {
            tvStatus.setText("No target locked");
        }
    }

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    @Override
    protected void onResume() {
        super.onResume();
        videoView.loadUrl(drone.getVideoStreamUrl());
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (pollHandler != null) pollHandler.removeCallbacks(pollRunnable);
        videoView.loadUrl("about:blank");
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (pollHandler != null) pollHandler.removeCallbacks(pollRunnable);
    }

    private void toast(String msg) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
    }
}
