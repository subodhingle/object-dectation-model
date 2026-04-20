package com.droneai.sdk.models;

import com.google.gson.annotations.SerializedName;
import java.util.List;
import java.util.Map;

public class FacesResponse {

    @SerializedName("enabled")
    public boolean enabled;

    @SerializedName("identities")
    public List<String> identities;

    @SerializedName("counts")
    public Map<String, Integer> counts;     // {"Atharva": 9, "Subodh": 5}

    @SerializedName("total_embeddings")
    public int totalEmbeddings;
}
