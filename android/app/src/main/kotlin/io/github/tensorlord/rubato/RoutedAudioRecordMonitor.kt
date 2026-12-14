package io.github.tensorlord.rubato

import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRecordingConfiguration
import android.media.AudioRouting
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import java.util.concurrent.Executor

/** Observes the recorder itself; callbacks are installed before startRecording. */
internal class RoutedAudioRecordMonitor(private val audio: AudioRecord, private val context: android.content.Context, private val selectedBuiltInDeviceId: Int?) : CaptureObservation {
    private val barrier = CaptureRevisionBarrier()
    private val routeThread = HandlerThread("audio-record-routing").apply { start() }
    private val routeListener = AudioRouting.OnRoutingChangedListener { changed() }
    private val recordingListener = object : AudioManager.AudioRecordingCallback() {
        override fun onRecordingConfigChanged(configs: MutableList<AudioRecordingConfiguration>) {
            changed()
        }
    }
    private var routeRegistered = false
    private var recordingRegistered = false

    fun registerBeforeCapture() {
        audio.addOnRoutingChangedListener(routeListener, Handler(routeThread.looper))
        routeRegistered = true
        if (Build.VERSION.SDK_INT >= 29) {
            audio.registerAudioRecordingCallback(Executor { it.run() }, recordingListener)
            recordingRegistered = true
        }
    }

    fun changed() = barrier.changed()
    override fun revision(): Long = barrier.revision()

    /** Null means a callback or fresh snapshot invalidated the whole read. */
    override fun submitIfStable(expectedRevision: Long, expected: CaptureRecordingSnapshot, submit: () -> Boolean): Boolean? =
        barrier.submitIfStable(expectedRevision, expected, ::snapshot, submit)

    override fun waitForChange(maxWaitMs: Long) = barrier.waitForChange(maxWaitMs)

    override fun snapshot(): CaptureRecordingSnapshot {
        val input = audio.routedDevice?.let { CaptureInputDevice(it.id, it.type) }
        if (Build.VERSION.SDK_INT < 29) {
            val format = audio.format
            return CaptureRecordingSnapshot(
                input, CapturePcmFormat(format.sampleRate, format.channelCount, format.encoding),
                null, null, silencingObservable = false, platformRecorder = audio, platformContext = context,
                selectedBuiltInDeviceId = selectedBuiltInDeviceId,
            )
        }
        val recording = audio.activeRecordingConfiguration
        fun pcm(format: android.media.AudioFormat) = CapturePcmFormat(format.sampleRate, format.channelCount, format.encoding)
        return CaptureRecordingSnapshot(input, recording?.clientFormat?.let(::pcm), recording?.format?.let(::pcm), recording?.isClientSilenced, platformRecorder = audio, platformContext = context, selectedBuiltInDeviceId = selectedBuiltInDeviceId)
    }

    fun close() {
        try {
            if (recordingRegistered && Build.VERSION.SDK_INT >= 29) audio.unregisterAudioRecordingCallback(recordingListener)
        } finally {
            try {
                if (routeRegistered) audio.removeOnRoutingChangedListener(routeListener)
            } finally {
                routeThread.quitSafely()
            }
        }
    }
}
