package io.github.tensorlord.rubato

import android.content.Context
import org.json.JSONObject

internal data class CaptureDeadlines(val teardownMs: Long, val routeActivationMs: Long) {
    companion object {
        fun load(context: Context): CaptureDeadlines {
            val text = context.assets.open("audio_capture.json").bufferedReader().use { it.readText() }
            val json = JSONObject(text.removePrefix("\uFEFF"))
            require(json.getInt("schemaVersion") == 1)
            fun positiveInteger(name: String): Long {
                val value = json.get(name)
                require(value is Int || value is Long)
                return (value as Number).toLong().also { require(it > 0) }
            }
            return CaptureDeadlines(positiveInteger("teardownDeadlineMs"), positiveInteger("routeActivationDeadlineMs"))
        }
    }
}

/** Deadline changes availability; only actual cleanup can free the token. */
internal object CaptureTeardownScheduler {
    private val executor = java.util.concurrent.ScheduledThreadPoolExecutor(1) { runnable ->
        Thread(runnable, "audio-capture-deadline").apply { isDaemon = true }
    }

    fun schedule(deadlineMs: Long, callback: () -> Unit) {
        executor.schedule(callback, deadlineMs, java.util.concurrent.TimeUnit.MILLISECONDS)
    }
}
