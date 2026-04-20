package com.droneai.sdk.models;

import com.google.gson.annotations.SerializedName;
import java.util.List;

/**
 * A detected object track returned by GET /tracks
 */
public class Track {

    @SerializedName("id")
    public int trackId;

    @SerializedName("class")
    public String className;

    @SerializedName("bbox")
    public List<Integer> bbox;          // [x1, y1, x2, y2]

    @SerializedName("confidence")
    public float confidence;

    @SerializedName("identity")
    public String identity;             // "Atharva", "Subodh", "Unknown", or null

    @SerializedName("face_conf")
    public Float faceConf;              // 0–100, null if not a person

    @SerializedName("face_label")
    public String faceLabel;            // "Person (Atharva) - 87%"

    // ── Convenience helpers ───────────────────────────────────────────────────

    public boolean isKnownPerson() {
        return identity != null && !identity.equals("Unknown");
    }

    public boolean isPerson() {
        return "person".equalsIgnoreCase(className)
            || "pedestrian".equalsIgnoreCase(className)
            || "people".equalsIgnoreCase(className);
    }

    /** Centre X of bounding box in pixels */
    public int getCenterX() {
        if (bbox == null || bbox.size() < 4) return 0;
        return (bbox.get(0) + bbox.get(2)) / 2;
    }

    /** Centre Y of bounding box in pixels */
    public int getCenterY() {
        if (bbox == null || bbox.size() < 4) return 0;
        return (bbox.get(1) + bbox.get(3)) / 2;
    }

    /** Display label — identity if known, class name otherwise */
    public String getDisplayLabel() {
        if (faceLabel != null) return faceLabel;
        return className != null ? className : "Unknown";
    }

    @Override
    public String toString() {
        return "Track{id=" + trackId + ", class=" + className
             + ", identity=" + identity + ", conf=" + confidence + "}";
    }
}
