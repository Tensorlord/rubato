package io.github.tensorlord.rubato

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRouting
import android.media.MediaRecorder
import android.os.Build
import android.os.Process
import android.os.SystemClock
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/** AudioManager and AudioRecord behind the probe's platform seam. Evaluation only. */
internal class HeadsetRouteProbeAndroidPlatform(
    private val context: Context,
) : HeadsetRouteProbePlatform {
    private val audioManager: AudioManager =
        context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
            ?: throw IllegalStateException("audio manager unavailable")

    override val supported: Boolean
        get() = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S

    override fun elapsedRealtimeMs(): Long = SystemClock.elapsedRealtime()

    override fun wallClockMs(): Long = System.currentTimeMillis()

    override fun localTime(wallClockMs: Long): String =
        SimpleDateFormat(AUDIOSERVICE_TIME_PATTERN, Locale.US).format(Date(wallClockMs))

    override fun sleep(ms: Long) = SystemClock.sleep(ms)

    override fun appUid(): Int = Process.myUid()

    override fun audioMode(): Int = audioManager.mode

    override fun hasRecordPermission(): Boolean =
        context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    override fun inputDevices(): List<OpenWakeWordRouteDevice> =
        audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS).map { info ->
            OpenWakeWordRouteDevice(
                info.id,
                info.type,
                try { info.sampleRates } catch (_: Throwable) { intArrayOf() },
                info,
            )
        }

    override fun inputAddress(device: OpenWakeWordRouteDevice): String = device.deviceInfo?.address.orEmpty()

    override fun communicationDevice(): HeadsetRouteDevice? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            throw IllegalStateException("communication device requires API 31")
        }
        return audioManager.communicationDevice?.let { HeadsetRouteDevice(it.type, it.id) }
    }

    override fun findCommunicationSink(route: OpenWakeWordSelectedRoute): HeadsetRouteCommunicationDevice? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
        val candidates = audioManager.availableCommunicationDevices.filter {
            it.type == route.device.type
        }
        val inputAddress = route.device.deviceInfo?.address.orEmpty()
        val paired = if (inputAddress.isBlank()) candidates else candidates.filter { it.address == inputAddress }
        if (paired.size != 1) return null
        return HeadsetRouteCommunicationDevice(paired.single().type, paired.single())
    }

    override fun setCommunicationDevice(device: HeadsetRouteCommunicationDevice): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            throw IllegalStateException("communication device selection requires API 31")
        }
        return audioManager.setCommunicationDevice(
            requireNotNull(device.platformDevice) { "platform communication device is unavailable" },
        )
    }

    override fun clearCommunicationDevice() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            throw IllegalStateException("communication device release requires API 31")
        }
        audioManager.clearCommunicationDevice()
    }

    override fun listenCommunicationDevice(onChange: (HeadsetRouteDevice?) -> Unit): AutoCloseable? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
        // One thread keeps callbacks in arrival order.
        val executor = Executors.newSingleThreadExecutor()
        val listener = AudioManager.OnCommunicationDeviceChangedListener { device ->
            onChange(device?.let { HeadsetRouteDevice(it.type, it.id) })
        }
        audioManager.addOnCommunicationDeviceChangedListener(executor, listener)
        return AutoCloseable {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audioManager.removeOnCommunicationDeviceChangedListener(listener)
            }
            executor.shutdown()
        }
    }

    // The runner checks RECORD_AUDIO before it opens a recorder.
    @SuppressLint("MissingPermission")
    override fun openRecorder(): HeadsetRouteProbeRecorder {
        val minBuffer = AudioRecord.getMinBufferSize(
            HeadsetRouteProbeSchema.SAMPLE_RATE,
            CHANNEL_CONFIG,
            ENCODING,
        )
        require(minBuffer > 0) { "audio record minimum buffer unavailable" }
        return AndroidHeadsetRouteRecorder(
            AudioRecord(
                MediaRecorder.AudioSource.MIC,
                HeadsetRouteProbeSchema.SAMPLE_RATE,
                CHANNEL_CONFIG,
                ENCODING,
                maxOf(minBuffer, HeadsetRouteProbeSchema.FRAME_BYTES),
            ),
        )
    }

    private class AndroidHeadsetRouteRecorder(
        private val record: AudioRecord,
    ) : HeadsetRouteProbeRecorder {
        private var routingListener: AudioRouting.OnRoutingChangedListener? = null

        override val initialized: Boolean get() = record.state == AudioRecord.STATE_INITIALIZED
        override val recording: Boolean get() = record.recordingState == AudioRecord.RECORDSTATE_RECORDING
        override val sampleRate: Int get() = record.sampleRate
        override val channelCount: Int get() = record.channelCount
        override val encoding: Int get() = record.audioFormat

        override fun setPreferredDevice(device: OpenWakeWordRouteDevice): Boolean =
            record.setPreferredDevice(
                requireNotNull(device.deviceInfo) { "selected input device is unavailable" },
            )

        override fun listenRouting(onChange: (HeadsetRouteDevice?) -> Unit) {
            val listener = AudioRouting.OnRoutingChangedListener { routing ->
                onChange(routing.routedDevice?.let(::device))
            }
            record.addOnRoutingChangedListener(listener, null)
            routingListener = listener
        }

        override fun startRecording() = record.startRecording()

        override fun routedDevice(): HeadsetRouteDevice? = record.routedDevice?.let(::device)

        override fun read(buffer: ByteArray): Int =
            record.read(buffer, 0, buffer.size, AudioRecord.READ_NON_BLOCKING)

        override fun stop() {
            routingListener?.let { record.removeOnRoutingChangedListener(it) }
            routingListener = null
            record.stop()
        }

        override fun release() = record.release()

        private fun device(info: AudioDeviceInfo) = HeadsetRouteDevice(info.type, info.id)
    }

    private companion object {
        const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
        /** Time format of the `dumpsys audio` event logs, for alignment by the extractor. */
        const val AUDIOSERVICE_TIME_PATTERN = "MM-dd HH:mm:ss:SSS"
    }
}
