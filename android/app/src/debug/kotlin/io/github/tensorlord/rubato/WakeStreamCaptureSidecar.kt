package io.github.tensorlord.rubato

import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

internal const val WAKE_STREAM_SIDECAR_SCHEMA_VERSION = 1

/**
 * The sidecar's `wake_handoff`: the app was told of no wake of this capture. Recordings without the
 * field come from builds in which a wake ended the capture.
 */
private const val WAKE_HANDOFF_WITHHELD = "withheld"

/** What the sidecar says beyond the session itself. */
internal data class WakeStreamCaptureOutcome(
    val pcmFileName: String,
    val pcmSha256: String,
    val scoresComplete: Boolean,
    val recorderAtEnd: Map<String, Any?>?,
)

internal object WakeStreamCaptureSidecar {
    fun utcTimestamp(wallClockMs: Long): String =
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.ROOT)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }
            .format(Date(wallClockMs))

    fun utcFileStamp(wallClockMs: Long): String =
        SimpleDateFormat("yyyyMMdd'T'HHmmssSSS", Locale.ROOT)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }
            .format(Date(wallClockMs))

    fun toJson(session: WakeStreamCaptureSession, outcome: WakeStreamCaptureOutcome): JSONObject {
        val scores = JSONArray()
        session.stepScores().forEach { step ->
            scores.put(
                JSONObject()
                    .put("step", step.step)
                    .put("end_sample", step.endSample)
                    .put("window_start_us", step.windowStartUs)
                    .put("capture_end_us", step.captureEndUs)
                    .put("score", step.score.toDouble())
                    .put("wake", step.wake),
            )
        }
        return JSONObject()
            .put("schema_version", WAKE_STREAM_SIDECAR_SCHEMA_VERSION)
            .put("pcm_file", outcome.pcmFileName)
            .put("pcm_sha256", outcome.pcmSha256)
            .put("sample_rate_hz", WAKE_STREAM_SAMPLE_RATE_HZ)
            .put("channels", 1)
            .put("sample_format", "pcm_s16le")
            .put("requested_seconds", session.request.seconds)
            .put("sample_count", session.buffer.size)
            .put("stop_reason", session.reason?.wireName)
            .put("wake_handoff", WAKE_HANDOFF_WITHHELD)
            .put("start_time_utc", utcTimestamp(session.startWallClockMs))
            .put("start_monotonic_us", session.startMonotonicUs)
            .put("capture_generation", session.generation)
            .put("first_sample_stream_index", session.firstSampleStreamIndex)
            .put("step_samples", WAKE_STREAM_STEP_SAMPLES)
            .put("scores_complete", outcome.scoresComplete && session.droppedScores == 0)
            .put("recorder_at_start", toJson(session.recorderAtStart))
            .put("recorder_at_end", outcome.recorderAtEnd?.let(::toJson) ?: JSONObject.NULL)
            .put("scores", scores)
    }

    private fun toJson(map: Map<String, Any?>): JSONObject {
        val json = JSONObject()
        map.forEach { (key, value) -> json.put(key, toJsonValue(value)) }
        return json
    }

    private fun toJsonValue(value: Any?): Any? = when (value) {
        null -> JSONObject.NULL
        is Map<*, *> -> JSONObject().also { json ->
            value.forEach { (key, item) -> json.put(key.toString(), toJsonValue(item)) }
        }
        is List<*> -> JSONArray().also { array -> value.forEach { array.put(toJsonValue(it)) } }
        else -> value
    }
}
