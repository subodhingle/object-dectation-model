package com.droneai.sdk.api;

import com.droneai.sdk.models.FacesResponse;
import com.droneai.sdk.models.LockRequest;
import com.droneai.sdk.models.StatusResponse;
import com.droneai.sdk.models.TracksResponse;
import com.google.gson.JsonObject;

import okhttp3.ResponseBody;
import retrofit2.Call;
import retrofit2.http.Body;
import retrofit2.http.DELETE;
import retrofit2.http.GET;
import retrofit2.http.POST;
import retrofit2.http.Path;
import retrofit2.http.Streaming;

/**
 * Retrofit interface mapping all Drone AI REST endpoints.
 */
public interface DroneApiService {

    // ── System ────────────────────────────────────────────────────────────────

    @GET("status")
    Call<StatusResponse> getStatus();

    @GET("telemetry")
    Call<JsonObject> getTelemetry();

    // ── Detection ─────────────────────────────────────────────────────────────

    @GET("tracks")
    Call<TracksResponse> getTracks();

    // ── Target Control ────────────────────────────────────────────────────────

    @POST("lock")
    Call<JsonObject> lock(@Body LockRequest request);

    @POST("unlock")
    Call<JsonObject> unlock();

    @POST("target-group")
    Call<JsonObject> setTargetGroup(@Body JsonObject body);

    // ── Follow ────────────────────────────────────────────────────────────────

    @POST("follow")
    Call<JsonObject> setFollow(@Body JsonObject body);

    // ── Flight ────────────────────────────────────────────────────────────────

    @POST("takeoff")
    Call<JsonObject> takeoff(@Body JsonObject body);

    @POST("land")
    Call<JsonObject> land();

    @POST("rtl")
    Call<JsonObject> returnToLaunch();

    @POST("velocity")
    Call<JsonObject> sendVelocity(@Body JsonObject body);

    // ── Face Recognition ──────────────────────────────────────────────────────

    @GET("faces")
    Call<FacesResponse> getFaces();

    @GET("faces/status")
    Call<JsonObject> getFaceStatus();

    @POST("faces/toggle")
    Call<JsonObject> toggleFaceRecog(@Body JsonObject body);

    @DELETE("faces/{name}")
    Call<JsonObject> deleteFace(@Path("name") String name);

    // ── Video Stream ──────────────────────────────────────────────────────────

    /** Raw MJPEG stream — use with MjpegView or WebView */
    @Streaming
    @GET("stream")
    Call<ResponseBody> getStream();
}
