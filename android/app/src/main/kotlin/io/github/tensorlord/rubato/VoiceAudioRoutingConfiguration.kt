package io.github.tensorlord.rubato

import android.content.Context
import org.json.JSONObject

/** Admission inputs for a command route; missing measurement values reject the manifest. */
internal data class VoiceAudioRoutingConfiguration(
    val deadlines: CaptureDeadlines,
    val commandUtteranceMaxMs: Long,
    val routeReleaseDeadlineMs: Long,
    val routeQuietIntervalMs: Long,
    val wakeRearmWithoutReleaseDeadlineMs: Long,
    /** Bounds the first non-zero verified frame after Connected, counted from the request call. */
    val firstLiveFrameDeadlineMs: Long,
    val automaticAcquisitionAttemptsPerEligibilityEvent: Int,
    val unknownStateSnapshotRetries: Int,
    /** Production rollout switch of headset command capture (true in the packaged voice_audio_routing.json). */
    val headsetCommandCaptureEnabled: Boolean,
) {
    fun routeDeadlines(): CommandRouteDeadlines = CommandRouteDeadlines(
        routeActivationMs = deadlines.routeActivationMs,
        firstLiveFrameMs = firstLiveFrameDeadlineMs,
        commandUtteranceMaxMs = commandUtteranceMaxMs,
        teardownMs = deadlines.teardownMs,
        routeReleaseMs = routeReleaseDeadlineMs,
        routeQuietIntervalMs = routeQuietIntervalMs,
        wakeRearmWithoutReleaseMs = wakeRearmWithoutReleaseDeadlineMs,
    )

    companion object {
        const val ASSET_NAME = "voice_audio_routing.json"
        private const val SCHEMA = "voice-audio-routing-v2"
        private val FIELDS = setOf(
            "schema", "routeReleaseDeadlineMs", "routeQuietIntervalMs", "wakeRearmWithoutReleaseDeadlineMs",
            "automaticAcquisitionAttemptsPerEligibilityEvent", "unknownStateSnapshotRetries",
            "firstLiveFrameDeadlineMs", "headsetCommandCaptureEnabled",
        )
        // The budgets the lifecycle implements; a manifest with other values is rejected.
        private const val ACCEPTED_ATTEMPTS_PER_ELIGIBILITY_EVENT = 1L
        private const val ACCEPTED_UNKNOWN_STATE_RETRIES = 0L

        fun load(context: Context, commandUtteranceMaxMs: Long): VoiceAudioRoutingConfiguration {
            val text = context.assets.open(ASSET_NAME).bufferedReader().use { it.readText() }
            val json = JSONObject(text.removePrefix("\uFEFF"))
            val values = mutableMapOf<String, Any?>()
            val keys = json.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                values[key] = json.get(key)
            }
            return parse(values, CaptureDeadlines.load(context), commandUtteranceMaxMs)
        }

        fun parse(
            values: Map<String, Any?>,
            deadlines: CaptureDeadlines,
            commandUtteranceMaxMs: Long,
        ): VoiceAudioRoutingConfiguration {
            require(values["schema"] == SCHEMA) { "unsupported routing schema" }
            // A field of an earlier schema (the removed loudness threshold among them) never passes silently.
            require(values.keys.all { it in FIELDS }) { "unknown routing field" }
            fun integer(key: String): Long {
                val value = values[key]
                require(value is Int || value is Long) { "missing or invalid $key" }
                return (value as Number).toLong()
            }
            fun positive(key: String): Long = integer(key).also { require(it > 0) { "invalid $key" } }

            val release = positive("routeReleaseDeadlineMs")
            val quiet = positive("routeQuietIntervalMs")
            val rearm = positive("wakeRearmWithoutReleaseDeadlineMs")
            val firstLiveFrame = positive("firstLiveFrameDeadlineMs")
            val attempts = integer("automaticAcquisitionAttemptsPerEligibilityEvent")
            val retries = integer("unknownStateSnapshotRetries")
            val enabled = values["headsetCommandCaptureEnabled"]
            require(enabled is Boolean) { "missing or invalid headsetCommandCaptureEnabled" }
            require(deadlines.teardownMs > 0 && deadlines.routeActivationMs > 0) { "invalid capture deadlines" }
            require(commandUtteranceMaxMs > 0) { "invalid command utterance cap" }
            require(deadlines.routeActivationMs < firstLiveFrame && firstLiveFrame < commandUtteranceMaxMs) {
                "first-live-frame deadline violates the request-call ordering"
            }
            require(quiet <= release && release < rearm) { "clear-call intervals violate the ordering" }
            require(attempts == ACCEPTED_ATTEMPTS_PER_ELIGIBILITY_EVENT && retries == ACCEPTED_UNKNOWN_STATE_RETRIES) {
                "unsupported retry budget"
            }
            return VoiceAudioRoutingConfiguration(
                deadlines, commandUtteranceMaxMs, release, quiet, rearm, firstLiveFrame,
                attempts.toInt(), retries.toInt(), enabled,
            )
        }
    }
}
