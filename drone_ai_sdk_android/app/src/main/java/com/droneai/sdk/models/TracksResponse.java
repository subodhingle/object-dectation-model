package com.droneai.sdk.models;

import com.google.gson.annotations.SerializedName;
import java.util.List;

public class TracksResponse {

    @SerializedName("count")
    public int count;

    @SerializedName("locked")
    public Integer lockedTrackId;   // null if nothing locked

    @SerializedName("tracks")
    public List<Track> tracks;

    /** Returns the currently locked track, or null */
    public Track getLockedTrack() {
        if (lockedTrackId == null || tracks == null) return null;
        for (Track t : tracks) {
            if (t.trackId == lockedTrackId) return t;
        }
        return null;
    }
}
