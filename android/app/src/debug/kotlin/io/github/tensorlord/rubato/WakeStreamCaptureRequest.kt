package io.github.tensorlord.rubato

import org.json.JSONException
import org.json.JSONObject

internal const val WAKE_STREAM_SAMPLE_RATE_HZ = 16_000

/** What the request file asks for: the next [seconds] of the wake stream. */
internal data class WakeStreamCaptureRequest(val seconds: Int) {
    val samples: Int get() = seconds * WAKE_STREAM_SAMPLE_RATE_HZ

    companion object {
        const val DIRECTORY_NAME = "wake_stream_capture"
        const val REQUEST_FILE_NAME = "request.json"
        const val ERROR_FILE_NAME = "request_error.json"

        /** 300 s of PCM16 is 9.6 MB, preallocated when the request is accepted. */
        const val MAX_SECONDS = 300

        private const val SECONDS_FIELD = "seconds"

        /** Parses the request file text; a refusal is an [IllegalArgumentException] naming the problem. */
        fun parse(text: String): WakeStreamCaptureRequest {
            val document = try {
                JSONObject(text)
            } catch (_: JSONException) {
                throw IllegalArgumentException("request is not a JSON object")
            }
            val value = document.opt(SECONDS_FIELD)
            require(value is Int || value is Long) { "\"seconds\" must be an integer" }
            val seconds = (value as Number).toLong()
            require(seconds in 1..MAX_SECONDS) { "\"seconds\" must be between 1 and $MAX_SECONDS" }
            return WakeStreamCaptureRequest(seconds.toInt())
        }
    }
}
