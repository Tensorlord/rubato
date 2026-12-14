package io.github.tensorlord.rubato

import android.content.Context
import kotlin.math.max

/**
 * Handle for a routed recorder session and its actual cleanup completion.
 * PCM remains with the native consumer; this interface emits no PCM metadata.
 */
internal interface OpenWakeWordAudioCaptureHandle {
    fun start(): Boolean

    fun stop()

    val readerExitedAndReleased: java.util.concurrent.CompletableFuture<Unit>
    val inputKindVerification: InputKindVerification?
        get() = null

    val startFailure: OpenWakeWordCaptureStartFailure?
        get() = null

    /** The first check that ended the reader by itself; null for a requested stop or while it runs. */
    val stopReason: RecorderStopReason?
        get() = null

    /**
     * The numeric diagnostics ([CaptureDiagnostics]) of the moment [stopReason] was latched; null
     * when no reason was latched or the reader had none to give.
     */
    val stopMetrics: String?
        get() = null

    /** The live recorder for read-only diagnostics, or null once released or when there is none. */
    fun activeRecorder(): android.media.AudioRecord? = null
}

internal data class OpenWakeWordCaptureStartFailure(
    val code: String,
    val message: String,
    val details: Map<String, Any?>? = null,
)

private class OpenWakeWordCaptureStartException(
    val code: String,
    override val message: String,
    val causeError: Throwable? = null,
) : Exception(message, causeError)

internal typealias OpenWakeWordNativeCaptureFactory = (
    Context,
    Long,
    () -> Boolean,
    (ShortArray, Long) -> Boolean,
    (String) -> Unit,
) -> OpenWakeWordAudioCaptureHandle

internal typealias OpenWakeWordRoutedCaptureFactory = (
    Context,
    Long,
    OpenWakeWordSelectedRoute,
    () -> Boolean,
    (ShortArray, Long) -> Boolean,
    (String) -> Unit,
) -> OpenWakeWordAudioCaptureHandle

/** Owns allocation, observation, fixed PCM reads and release for one input. */
internal class RoutedAudioRecord(
    private val context: Context,
    private val clockOffsetUs: Long,
    private val awaitSlot: () -> Boolean,
    private val submit: (ShortArray, Long) -> Boolean,
    private val onFailure: (String) -> Unit,
    private val selectedRoute: OpenWakeWordSelectedRoute? = null,
    private val routeActivationDeadlineMs: Long,
    private val inputKindVerifier: CaptureInputKindVerifier = PlatformCaptureInputKindVerifier(),
    /**
     * Whether this recorder starts before its headset link is live (the command route). Its reader
     * then rides out the checks a link-up can trip for [routeActivationDeadlineMs] after it started.
     */
    private val startsBeforeLinkUp: Boolean = false,
    /** What a batch's capture time and the reader's liveness rest on; see [CaptureTimestampPolicy]. */
    private val timestamps: CaptureTimestampPolicy = CaptureTimestampPolicy.HARDWARE_REQUIRED,
): OpenWakeWordAudioCaptureHandle {
    @Volatile private var monitor: RoutedAudioRecordMonitor? = null
    @Volatile override var inputKindVerification: InputKindVerification? = null
        private set
    @Volatile override var stopReason: RecorderStopReason? = null
        private set
    @Volatile override var stopMetrics: String? = null
        private set
    private val verifier = CaptureAdmissionVerifier(
        inputKindVerifier,
        if (selectedRoute == null) CaptureInputKind.BUILT_IN else CaptureInputKind.BLUETOOTH_SCO,
        selectedRoute?.device?.id,
        CapturePcmFormat(SAMPLE_RATE, 1, android.media.AudioFormat.ENCODING_PCM_16BIT),
    )
    private val lifetime = RecorderLifetime<android.media.AudioRecord>(
        stopRecorder = { it.stop() },
        releaseRecorder = { audio ->
            try { monitor?.close() } finally { audio.release() }
        },
    )
    override val readerExitedAndReleased get() = lifetime.readerExitedAndReleased
    override fun activeRecorder(): android.media.AudioRecord? = lifetime.liveRecorder()
    override var startFailure: OpenWakeWordCaptureStartFailure? = null
        private set

    override fun start(): Boolean {
        if (!lifetime.begin()) return false
        var readerOwnsCleanup = false
        startFailure = null
        try {
            check(
                context.checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) ==
                    android.content.pm.PackageManager.PERMISSION_GRANTED,
            ) { "RECORD_AUDIO is not granted" }
            val minBuffer = android.media.AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                android.media.AudioFormat.CHANNEL_IN_MONO,
                android.media.AudioFormat.ENCODING_PCM_16BIT,
            )
            check(minBuffer > 0) { "AudioRecord minimum buffer is unavailable" }
            var selectedBuiltInDeviceId: Int? = null
            val audio = prepareOwnedRecorder(
                lifetime,
                allocate = {
                    android.media.AudioRecord(
                        android.media.MediaRecorder.AudioSource.MIC,
                        SAMPLE_RATE,
                        android.media.AudioFormat.CHANNEL_IN_MONO,
                        android.media.AudioFormat.ENCODING_PCM_16BIT,
                        max(minBuffer, FRAME_BYTES),
                    )
                },
                initialize = { recorder ->
                    check(recorder.state == android.media.AudioRecord.STATE_INITIALIZED) {
                        "AudioRecord is not initialized"
                    }
                },
                selectInput = { recorder ->
                    if (selectedRoute == null) {
                        val config = org.json.JSONObject(context.assets.open("audio_capture.json").bufferedReader().use { it.readText() }.removePrefix("\uFEFF"))
                        val address = config.get("builtInMicrophoneAddress")
                        require(address is String && address.isNotBlank() && address.length <= 64)
                        val manager = context.getSystemService(Context.AUDIO_SERVICE) as android.media.AudioManager
                        val device = selectBuiltInInput(
                            manager.getDevices(android.media.AudioManager.GET_DEVICES_INPUTS).toList(), address,
                            { it.type }, { it.address },
                        )
                        if (device != null && recorder.setPreferredDevice(device)) selectedBuiltInDeviceId = device.id
                    }
                    selectedRoute?.let { route ->
                        val info = route.device.deviceInfo
                            ?: throw OpenWakeWordCaptureStartException(
                                OpenWakeWordError.ROUTE_SELECTION,
                                "selected Bluetooth SCO input is no longer available",
                            )
                        try {
                            check(recorder.setPreferredDevice(info)) {
                                "AudioRecord preferred Bluetooth SCO input was rejected"
                            }
                        } catch (error: Throwable) {
                            throw OpenWakeWordCaptureStartException(
                                OpenWakeWordError.ROUTE_SELECTION,
                                "AudioRecord preferred Bluetooth SCO input could not be selected",
                                error,
                            )
                        }
                    }
                },
                registerCallbacks = { recorder ->
                    val observer = RoutedAudioRecordMonitor(recorder, context, selectedBuiltInDeviceId)
                    monitor = observer
                    observer.registerBeforeCapture()
                },
                startCapture = { it.startRecording() },
            ) ?: return false
            val observer = checkNotNull(monitor)
            if (!awaitVerifiedInput(observer)) return false
            startRecorderReader({ readLoop(audio) }, { lifetime.finish() })
            readerOwnsCleanup = true
            return true
        } catch (error: Throwable) {
            if (error is OpenWakeWordCaptureStartException) {
                startFailure = OpenWakeWordCaptureStartFailure(error.code, error.message)
                latchStopReason(RecorderStopReason.START_REJECTED)
            } else if (lifetime.isActive()) {
                failReader(RecorderStopReason.START_FAILED, error::class.java.simpleName)
            }
            return false
        } finally {
            if (!readerOwnsCleanup) {
                lifetime.requestStop()
                // A platform stop/release may itself block. Leave cleanup with
                // its owner while the caller publishes the teardown deadline.
                try {
                    Thread({ lifetime.finish() }, "audio-record-startup-cleanup").apply {
                        isDaemon = true
                        start()
                    }
                } catch (_: Throwable) {
                    lifetime.finish()
                }
            }
        }
    }

    private fun readLoop(audio: android.media.AudioRecord) {
        val source = object : CapturePcmSource {
            private val platformTimestamp = android.media.AudioTimestamp()

            override fun read(buffer: ByteArray): Int = audio.read(buffer, 0, buffer.size)

            override val sampleRate: Int get() = audio.sampleRate

            override fun timestamp(): CapturePcmTimestamp? =
                if (audio.getTimestamp(
                        platformTimestamp,
                        android.media.AudioTimestamp.TIMEBASE_MONOTONIC,
                    ) == android.media.AudioRecord.SUCCESS
                ) {
                    CapturePcmTimestamp(platformTimestamp.framePosition, platformTimestamp.nanoTime)
                } else {
                    null
                }
        }
        // Every other recorder starts on a route that is already live and stays strict.
        val tolerance = LinkUpTolerance(if (startsBeforeLinkUp) routeActivationDeadlineMs else 0L) {
            java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(System.nanoTime())
        }
        val reportedTransitions = mutableSetOf<RecorderStopReason>()
        val loop = CaptureReadLoop(
            source = source,
            observation = checkNotNull(monitor),
            verifier = verifier,
            expectedSampleRate = SAMPLE_RATE,
            clockOffsetUs = clockOffsetUs,
            tolerance = tolerance,
            timestamps = timestamps,
            settleWaitMs = ROUTE_RECHECK_INTERVAL_MS,
            awaitSlot = awaitSlot,
            isActive = { isActive() },
            submit = submit,
            onVerification = { inputKindVerification = it },
            fail = { reason, failureType, metrics -> failReader(reason, failureType, metrics) },
            tolerated = { reason ->
                // Names the check once per reader, so a recovered link-up is still visible in logcat.
                if (reportedTransitions.add(reason)) android.util.Log.i(TAG, "link-up transition rode out ${reason.name}")
            },
            // Numbers only (see CaptureDiagnostics); the reader summary below closes the account.
            onFirstClockOrigin = { metrics -> android.util.Log.i(TAG, "hardware timestamp rejected $metrics") },
            nowNanoTime = { System.nanoTime() },
        )
        try {
            loop.run()
        } finally {
            android.util.Log.i(TAG, "capture reader summary ${loop.diagnosticsText()}")
        }
    }

    /** Keeps the first reason a running reader stopped for; [failureType] goes to the owner as before. */
    private fun failReader(reason: RecorderStopReason, failureType: String, metrics: String? = null) {
        latchStopReason(reason, metrics)
        onFailure(failureType)
    }

    private fun latchStopReason(reason: RecorderStopReason, metrics: String? = null) {
        if (isActive() && stopReason == null) {
            // The metrics are set first: the reader-exit watcher reads the reason, then the metrics.
            stopMetrics = metrics
            stopReason = reason
        }
    }

    private fun awaitVerifiedInput(observer: RoutedAudioRecordMonitor): Boolean {
        val requested = if (selectedRoute == null) CaptureInputKind.BUILT_IN else CaptureInputKind.BLUETOOTH_SCO
        val readiness = CaptureReadiness(verifier, requested, routeActivationDeadlineMs, ROUTE_RECHECK_INTERVAL_MS) {
            java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(System.nanoTime())
        }
        return when (val admission = readiness.await(lifetime::isActive, observer::snapshot, observer::waitForChange)) {
            null -> false
            CaptureAdmission.VERIFIED -> { inputKindVerification = InputKindVerification.VERIFIED; true }
            CaptureAdmission.UNVERIFIED -> { inputKindVerification = InputKindVerification.UNVERIFIABLE; true }
            else -> throw OpenWakeWordCaptureStartException(
                if (selectedRoute == null) OpenWakeWordError.CAPTURE else OpenWakeWordError.ROUTE_SELECTION,
                "AudioRecord input or recording configuration could not be verified: $admission",
            )
        }
    }

    override fun stop() = lifetime.requestStop()

    private fun isActive(): Boolean = lifetime.isActive()

    companion object {
        /** Failure type of a recorder the platform silenced without a mode change. */
        internal const val SILENCED_FAILURE = "AudioRecord was silenced by the platform"
        /** Log tag of the numeric native diagnostics; the evidence tool filters on it. */
        internal const val TAG = "RoutedAudioRecord"
        private const val SAMPLE_RATE = 16_000
        private const val ROUTE_RECHECK_INTERVAL_MS = 50L
        private const val FRAME_BYTES = CaptureReadLoop.FRAME_BYTES
    }
}
