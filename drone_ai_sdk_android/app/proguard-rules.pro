# Keep Retrofit + Gson model classes
-keepattributes Signature
-keepattributes *Annotation*
-keep class com.droneai.sdk.models.** { *; }
-keep interface com.droneai.sdk.api.** { *; }
-dontwarn okhttp3.**
-dontwarn retrofit2.**
