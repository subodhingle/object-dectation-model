package com.droneai.sdk.models;

import com.google.gson.annotations.SerializedName;

public class LockRequest {

    @SerializedName("track_id")
    public Integer trackId;

    @SerializedName("x")
    public Integer x;

    @SerializedName("y")
    public Integer y;

    /** Auto-lock closest person */
    public static LockRequest autoLock() {
        return new LockRequest();
    }

    /** Lock specific track by ID */
    public static LockRequest byId(int trackId) {
        LockRequest r = new LockRequest();
        r.trackId = trackId;
        return r;
    }

    /** Lock by tap position (pixel coords) */
    public static LockRequest byTap(int x, int y) {
        LockRequest r = new LockRequest();
        r.x = x;
        r.y = y;
        return r;
    }
}
