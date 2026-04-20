package com.droneai.sdk.models;

import com.google.gson.annotations.SerializedName;

public class StatusResponse {

    @SerializedName("running")
    public boolean running;

    @SerializedName("follow_enabled")
    public boolean followEnabled;

    @SerializedName("follow_status")
    public String followStatus;

    @SerializedName("follow_direction")
    public String followDirection;

    @SerializedName("locked_track_id")
    public Integer lockedTrackId;

    @SerializedName("target_group")
    public String targetGroup;

    @SerializedName("mavlink_enabled")
    public boolean mavlinkEnabled;
}
