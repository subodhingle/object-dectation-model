package com.droneai.sdk;

import android.os.Handler;
import android.os.Looper;

import com.droneai.sdk.api.DroneApiService;
import com.droneai.sdk.models.FacesResponse;
import com.droneai.sdk.models.LockRequest;
import com.droneai.sdk.models.StatusResponse;
import com.droneai.sdk.models.Track;
import com.droneai.sdk.models.TracksResponse;
import com.google.gson.Gson;
import com.google.gson.JsonObject;

import java.util.List;
import java.util.concurrent.TimeUnit;

import okhttp3.OkHttpClient;
import retrofit2.Call;
import retrofit2.Callback;
import retrofit2.Response;
import retrofit2.Retrofit;
import retrofit2.converter.gson.GsonConverterFactory;

/**
 * DroneAIClient — Android SDK for the Drone AI System
 * =====================================================
 * Single entry point for all drone + face recognition operations.
 *
 * Usage:
 *   DroneAIClient drone = new DroneAIClient("192.168.1.100");
 *   drone.getTracks(tracks -> { ... });
 *   drone.autoLock(result -> { ... });
 *   drone.setFollow(true, result -> { ... });
 *
 * All callbacks are delivered on the main (UI) thread.
 */
public class DroneAIClient {

    // ── Callback interfaces ───────────────────────────────────────────────────

    public interface Callback<T> {
        void onSuccess(T result);
        void onError(String message);
    }

    public interface TrackCallback    extends Callback<TracksResponse> {}
    public interface StatusCallback   extends Callback<StatusResponse> {}
    public interface FacesCallback    extends Callback<FacesResponse>  {}
    public interface SimpleCallback   extends Callback<String>         {}

    // ── Fields ────────────────────────────────────────────────────────────────

    private final DroneApiService api;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final String baseUrl;
    private final Gson gson = new Gson();

    // ── Constructor ───────────────────────────────────────────────────────────

    /**
     * @param host  IP address of the drone/PC running the AI system (e.g. "192.168.1.100")
     * @param port  API port (default 8000)
     */
    public DroneAIClient(String host, int port) {
        this.baseUrl = "http://" + host + ":" + port + "/";

        OkHttpClient httpClient = new OkHttpClient.Builder()
            .connectTimeout(4, TimeUnit.SECONDS)
            .readTimeout(6, TimeUnit.SECONDS)
            .writeTimeout(4, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)
            .build();

        Retrofit retrofit = new Retrofit.Builder()
            .baseUrl(baseUrl)
            .client(httpClient)
            .addConverterFactory(GsonConverterFactory.create())
            .build();

        api = retrofit.create(DroneApiService.class);
    }

    /** Default port 8000 */
    public DroneAIClient(String host) {
        this(host, 8000);
    }

    public String getBaseUrl()   { return baseUrl; }
    public String getStreamUrl() { return baseUrl + "stream"; }

    // ── System ────────────────────────────────────────────────────────────────

    /**
     * Get full system status (follow mode, locked target, velocities).
     */
    public void getStatus(StatusCallback cb) {
        api.getStatus().enqueue(wrap(cb));
    }

    // ── Detection + Face Recognition ─────────────────────────────────────────

    /**
     * Get all current tracks with identity labels.
     * Each Track has: trackId, className, bbox, confidence,
     *                 identity ("Atharva"/"Unknown"/null), faceLabel
     */
    public void getTracks(TrackCallback cb) {
        api.getTracks().enqueue(wrap(cb));
    }

    /**
     * Get only person tracks that have been identified.
     */
    public void getIdentifiedPersons(final Callback<List<Track>> cb) {
        api.getTracks().enqueue(new retrofit2.Callback<TracksResponse>() {
            @Override
            public void onResponse(Call<TracksResponse> call,
                                   Response<TracksResponse> response) {
                if (response.isSuccessful() && response.body() != null) {
                    List<Track> all = response.body().tracks;
                    List<Track> persons = new java.util.ArrayList<>();
                    if (all != null) {
                        for (Track t : all) {
                            if (t.isPerson()) persons.add(t);
                        }
                    }
                    deliverSuccess(cb, persons);
                } else {
                    deliverError(cb, "HTTP " + response.code());
                }
            }
            @Override
            public void onFailure(Call<TracksResponse> call, Throwable t) {
                deliverError(cb, t.getMessage());
            }
        });
    }

    // ── Locking ───────────────────────────────────────────────────────────────

    /** Auto-lock the closest person to frame centre */
    public void autoLock(SimpleCallback cb) {
        api.lock(LockRequest.autoLock()).enqueue(simpleWrap(cb));
    }

    /** Lock a specific track by ID */
    public void lockById(int trackId, SimpleCallback cb) {
        api.lock(LockRequest.byId(trackId)).enqueue(simpleWrap(cb));
    }

    /**
     * Lock by tap position on the video view.
     * Pass the pixel coordinates of the tap on the video frame.
     *
     * @param tapX  x pixel on the video frame (not screen)
     * @param tapY  y pixel on the video frame (not screen)
     */
    public void lockByTap(int tapX, int tapY, SimpleCallback cb) {
        api.lock(LockRequest.byTap(tapX, tapY)).enqueue(simpleWrap(cb));
    }

    /** Release lock */
    public void unlock(SimpleCallback cb) {
        api.unlock().enqueue(simpleWrap(cb));
    }

    // ── Follow ────────────────────────────────────────────────────────────────

    /** Enable or disable follow mode */
    public void setFollow(boolean enabled, SimpleCallback cb) {
        JsonObject body = new JsonObject();
        body.addProperty("enabled", enabled);
        api.setFollow(body).enqueue(simpleWrap(cb));
    }

    // ── Target Group ──────────────────────────────────────────────────────────

    /**
     * Set which class of objects to detect and lock.
     * @param group  "Person", "Vehicle", "Two-Wheeler", "Anti-Drone", "All Objects"
     */
    public void setTargetGroup(String group, SimpleCallback cb) {
        JsonObject body = new JsonObject();
        body.addProperty("group", group);
        api.setTargetGroup(body).enqueue(simpleWrap(cb));
    }

    // ── Flight Commands ───────────────────────────────────────────────────────

    public void takeoff(float altitudeMeters, SimpleCallback cb) {
        JsonObject body = new JsonObject();
        body.addProperty("altitude", altitudeMeters);
        api.takeoff(body).enqueue(simpleWrap(cb));
    }

    public void land(SimpleCallback cb) {
        api.land().enqueue(simpleWrap(cb));
    }

    public void returnToLaunch(SimpleCallback cb) {
        api.returnToLaunch().enqueue(simpleWrap(cb));
    }

    /**
     * Send manual velocity command.
     * @param vx       forward m/s
     * @param vy       right m/s
     * @param vz       down m/s
     * @param yawRate  rad/s
     */
    public void sendVelocity(float vx, float vy, float vz, float yawRate,
                              SimpleCallback cb) {
        JsonObject body = new JsonObject();
        body.addProperty("vx", vx);
        body.addProperty("vy", vy);
        body.addProperty("vz", vz);
        body.addProperty("yaw_rate", yawRate);
        api.sendVelocity(body).enqueue(simpleWrap(cb));
    }

    // ── Face Recognition ──────────────────────────────────────────────────────

    /** Get list of enrolled identities */
    public void getFaces(FacesCallback cb) {
        api.getFaces().enqueue(wrap(cb));
    }

    /** Enable or disable face recognition */
    public void setFaceRecog(boolean enabled, SimpleCallback cb) {
        JsonObject body = new JsonObject();
        body.addProperty("enabled", enabled);
        api.toggleFaceRecog(body).enqueue(simpleWrap(cb));
    }

    /** Remove an enrolled identity */
    public void deleteFace(String name, SimpleCallback cb) {
        api.deleteFace(name).enqueue(simpleWrap(cb));
    }

    // ── Video Stream URL ──────────────────────────────────────────────────────

    /**
     * Returns the MJPEG stream URL.
     * Load this into a WebView or use with Glide/Picasso.
     *
     * WebView example:
     *   webView.loadUrl(drone.getStreamUrl());
     *
     * Glide example (single frame):
     *   Glide.with(ctx).load(drone.getStreamUrl()).into(imageView);
     */
    public String getVideoStreamUrl() {
        return getStreamUrl();
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    private <T> retrofit2.Callback<T> wrap(final Callback<T> cb) {
        return new retrofit2.Callback<T>() {
            @Override
            public void onResponse(Call<T> call, Response<T> response) {
                if (response.isSuccessful() && response.body() != null) {
                    deliverSuccess(cb, response.body());
                } else {
                    deliverError(cb, "HTTP " + response.code());
                }
            }
            @Override
            public void onFailure(Call<T> call, Throwable t) {
                deliverError(cb, t.getMessage() != null ? t.getMessage() : "Connection failed");
            }
        };
    }

    private retrofit2.Callback<JsonObject> simpleWrap(final SimpleCallback cb) {
        return new retrofit2.Callback<JsonObject>() {
            @Override
            public void onResponse(Call<JsonObject> call, Response<JsonObject> response) {
                if (response.isSuccessful()) {
                    String msg = response.body() != null ? response.body().toString() : "ok";
                    deliverSuccess(cb, msg);
                } else {
                    deliverError(cb, "HTTP " + response.code());
                }
            }
            @Override
            public void onFailure(Call<JsonObject> call, Throwable t) {
                deliverError(cb, t.getMessage() != null ? t.getMessage() : "Connection failed");
            }
        };
    }

    private <T> void deliverSuccess(final Callback<T> cb, final T result) {
        if (cb == null) return;
        mainHandler.post(() -> cb.onSuccess(result));
    }

    private <T> void deliverError(final Callback<T> cb, final String msg) {
        if (cb == null) return;
        mainHandler.post(() -> cb.onError(msg));
    }
}
