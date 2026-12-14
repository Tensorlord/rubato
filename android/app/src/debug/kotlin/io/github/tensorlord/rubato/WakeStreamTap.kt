package io.github.tensorlord.rubato

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioRecord
import android.os.Build
import android.util.Log
import java.io.File

/**
 * Debug builds: forwards the wake stream to [WakeStreamCaptureService]. The
 * release and profile source sets hold a no-op object of the same name.
 */
internal object WakeStreamTap {
    private const val LOG_TAG = "WakeStreamCapture"

    @Volatile
    private var service: WakeStreamCaptureService? = null

    fun captureStarted(
        context: Context,
        generation: Long,
        recorder: () -> AudioRecord?,
    ) {
        // A diagnostic must never stop the wake path from starting: a failure here only means no recording.
        try {
            val active = service ?: synchronized(this) {
                service ?: WakeStreamCaptureService(
                    File(context.filesDir, WakeStreamCaptureRequest.DIRECTORY_NAME),
                ).also { service = it }
            }
            active.onCaptureStarted(generation) { recorder()?.let(::describeRecorder) }
        } catch (error: RuntimeException) {
            // Log itself is unavailable in JVM unit tests.
            runCatching { Log.w(LOG_TAG, "wake-stream capture unavailable: ${error.message}") }
        }
    }

    // The two per-frame hooks swallow RuntimeException for the same reason: a diagnostic must not
    // fail the capture or evaluation thread it observes (their own tests cover the failure modes).
    fun frame(generation: Long, samples: ShortArray, captureStartUs: Long) {
        try {
            service?.onFrame(generation, samples, captureStartUs)
        } catch (_: RuntimeException) {
        }
    }

    fun frameScored(
        generation: Long,
        frameSamples: Int,
        pendingSamples: Int,
        records: List<ScoreRecord>,
    ): List<ScoreRecord> = try {
        service?.onFrameScored(generation, frameSamples, pendingSamples, records) ?: records
    } catch (_: RuntimeException) {
        records
    }

    fun captureStopped() {
        service?.onCaptureStopped()
    }

    /**
     * Routed input, audio session and active microphones of a live recorder.
     * Device addresses are left out; the product name and type identify the device.
     */
    private fun describeRecorder(audio: AudioRecord): Map<String, Any?> {
        val microphones = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            audio.activeMicrophones.map { microphone ->
                mapOf(
                    "description" to microphone.description,
                    "id" to microphone.id,
                    "type" to microphone.type,
                    "location" to microphone.location,
                    "group" to microphone.group,
                )
            }
        } else {
            null
        }
        return mapOf(
            "routed_input_device" to audio.routedDevice?.let(::describeDevice),
            "audio_session_id" to audio.audioSessionId,
            "sample_rate_hz" to audio.sampleRate,
            "active_microphones" to microphones,
        )
    }

    private fun describeDevice(device: AudioDeviceInfo): Map<String, Any?> = mapOf(
        "id" to device.id,
        "type" to device.type,
        "product_name" to device.productName.toString(),
    )
}
