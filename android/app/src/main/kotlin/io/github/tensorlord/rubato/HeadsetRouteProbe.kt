package io.github.tensorlord.rubato

import android.media.AudioDeviceInfo
import android.media.AudioManager

/** Versioned, metadata-only route feasibility probe. This is not production routing. */
internal object HeadsetRouteProbeSchema {
    const val SCHEMA = "voice-audio-routing-fixtures-v1"
    const val VERSION = 2
    const val RESULT_SCHEMA = "voice-audio-routing-probe-result-v3"
    const val RESULT_VERSION = 3
    const val MAX_TRIALS = 64
    const val MAX_FRAMES_PER_TRIAL = 8
    const val MAX_READ_DEADLINE_MS = 10_000L
    const val MAX_TEARDOWN_DEADLINE_MS = 5_000L
    const val MAX_DELAYED_CONSUMPTION_MS = 2_000L
    const val MAX_HOLD_MS = 60_000L
    const val MAX_POST_CLEAR_OBSERVATION_MS = 10_000L
    const val MAX_ADDRESS_LENGTH = 64
    const val MAX_EVENTS_PER_TRIAL = 256
    const val WAIT_POLL_MS = 5L
    const val SAMPLE_RATE = 16_000
    const val FRAME_SAMPLES = 512
    const val FRAME_BYTES = FRAME_SAMPLES * 2
    const val ROUTE_BUILT_IN = "builtIn"
    const val ROUTE_BLUETOOTH_SCO = "bluetoothSco"
    const val START_AFTER_CLEAR_OFFSET = "afterClearOffset"
    const val START_RELEASE_EDGE = "releaseEdge"
    const val START_OBSERVATION_WINDOW_END = "observationWindowEnd"
    val START_OFFSETS_MS = setOf(0L, 100L, 250L, 500L)
    val FORCED_ACTIVATION_DEADLINES_MS = setOf(50L, 150L, 300L)
    val CROSSING_THRESHOLDS = listOf(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
}

internal object HeadsetRouteProbeResultContract {
    private val requiredTrialFields = setOf(
        "requestedRoute",
        "start",
        "origin",
        "eventLog",
        "edges",
        "postClear",
        "forcedExpiry",
        "request",
        "readiness",
        "clientFormat",
        "silencing",
        "readerTeardown",
        "recorder",
        "routeRelease",
        "communicationSink",
        "actualInput",
    )

    fun isSafe(result: Map<String, Any?>): Boolean {
        if (result["schema"] != HeadsetRouteProbeSchema.RESULT_SCHEMA ||
            result["version"] != HeadsetRouteProbeSchema.RESULT_VERSION ||
            result["metadataOnly"] != true ||
            result["pcmRetained"] != false ||
            result["transcriptRetained"] != false
        ) return false
        val recognizer = result["systemRecognizerTeardown"] as? Map<*, *>
            ?: return false
        if (recognizer["status"] != "releaseUnavailable" ||
            recognizer["releaseEvidence"] != "unavailable"
        ) return false
        val cleanup = result["cleanup"] as? Map<*, *> ?: return false
        if (cleanup["status"] != "completed" || cleanup["routeRequestReleased"] != true) return false
        return (result["trials"] as? List<*>)?.all { trial ->
            val fields = (trial as? Map<*, *>)?.keys ?: return@all false
            requiredTrialFields.all(fields::contains)
        } == true
    }
}

/**
 * Counts mono PCM16 sample frames from every read, partial reads included. The legacy
 * buffer counts (`frames`, `nonSilentFrames`) keep their meaning: complete reads only.
 */
internal class HeadsetRouteReadCounter(private val bufferBytes: Int) {
    val firstCrossingMs = linkedMapOf<Int, Long>()
    var frames = 0
        private set
    var nonSilentFrames = 0
        private set
    var receivedFrames = 0
        private set
    var silentFrames = 0
        private set
    var discardedFrames = 0
        private set
    var maxAbsSample = 0
        private set

    fun record(bytes: ByteArray, count: Int, offsetMs: Long) {
        if (count < 0) throw IllegalStateException("audio read failed: $count")
        require(count <= bytes.size && count % 2 == 0) { "invalid PCM16 read size" }
        var nonZero = false
        for (index in 0 until count step 2) {
            val sample = ((bytes[index + 1].toInt() shl 8) or
                (bytes[index].toInt() and 0xff)).toShort().toInt()
            receivedFrames++
            if (sample == 0) silentFrames++ else nonZero = true
            val magnitude = kotlin.math.abs(sample)
            maxAbsSample = maxOf(maxAbsSample, magnitude)
            for (threshold in HeadsetRouteProbeSchema.CROSSING_THRESHOLDS) {
                if (magnitude >= threshold && threshold !in firstCrossingMs) {
                    firstCrossingMs[threshold] = offsetMs
                }
            }
        }
        if (count == bufferBytes) {
            frames++
            if (nonZero) nonSilentFrames++
        }
    }
}

/** A device as the probe reports it: type and current-run id, never an address. */
internal data class HeadsetRouteDevice(val type: Int, val id: Int) {
    val isBluetoothSco: Boolean get() = type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
}

internal interface HeadsetRouteCommunicationApi {
    val supported: Boolean
    fun setCommunicationDevice(device: HeadsetRouteCommunicationDevice): Boolean
    fun clearCommunicationDevice()
}

internal data class HeadsetRouteCommunicationDevice(
    val type: Int,
    val platformDevice: android.media.AudioDeviceInfo? = null,
)

internal class HeadsetRouteCommunicationLease(
    private val api: HeadsetRouteCommunicationApi,
) {
    var acquired = false
        private set

    fun request(device: HeadsetRouteCommunicationDevice): Map<String, Any?> {
        if (!api.supported) {
            return mapOf(
                "status" to "unsupported",
                "source" to "AudioManager.setCommunicationDevice",
                "reason" to "requiresApi31",
            )
        }
        return try {
            val accepted = api.setCommunicationDevice(device)
            if (accepted) acquired = true
            mapOf(
                "status" to if (accepted) "accepted" else "rejected",
                "source" to "AudioManager.setCommunicationDevice",
                "accepted" to accepted,
                "deviceType" to device.type,
            )
        } catch (error: Throwable) {
            mapOf(
                "status" to "failed",
                "source" to "AudioManager.setCommunicationDevice",
                "reason" to error::class.java.simpleName,
            )
        }
    }

    fun release(): Map<String, Any?> {
        if (!api.supported) {
            return mapOf(
                "status" to "unsupported",
                "source" to "AudioManager.clearCommunicationDevice",
                "reason" to "requiresApi31",
            )
        }
        if (!acquired) {
            return mapOf(
                "status" to "notRequired",
                "source" to "AudioManager.clearCommunicationDevice",
                "reason" to "requestNotAccepted",
            )
        }
        return try {
            api.clearCommunicationDevice()
            acquired = false
            mapOf(
                "status" to "released",
                "source" to "AudioManager.clearCommunicationDevice",
                "releaseEvidence" to "clearCommunicationDeviceInvoked",
            )
        } catch (error: Throwable) {
            mapOf(
                "status" to "releaseFailed",
                "source" to "AudioManager.clearCommunicationDevice",
                "reason" to error::class.java.simpleName,
            )
        }
    }
}

internal object HeadsetRouteProbeEligibility {
    fun isNormalMode(mode: Int): Boolean = mode == AudioManager.MODE_NORMAL
}

internal class HeadsetRouteProbeRecorderAdmission<T>(
    private val modeProvider: () -> Int,
) {
    fun open(factory: () -> T): T? =
        if (HeadsetRouteProbeEligibility.isNormalMode(modeProvider())) factory() else null

    fun <R> read(action: () -> R): R? {
        if (!HeadsetRouteProbeEligibility.isNormalMode(modeProvider())) return null
        return action()
    }
}

/** The recorder operations the probe uses; the Android implementation wraps AudioRecord. */
internal interface HeadsetRouteProbeRecorder {
    val initialized: Boolean
    val recording: Boolean
    val sampleRate: Int
    val channelCount: Int
    val encoding: Int
    fun setPreferredDevice(device: OpenWakeWordRouteDevice): Boolean
    fun listenRouting(onChange: (HeadsetRouteDevice?) -> Unit)
    fun startRecording()
    fun routedDevice(): HeadsetRouteDevice?
    /** Non-blocking read into [buffer]; returns the byte count or a negative error. */
    fun read(buffer: ByteArray): Int
    fun stop()
    fun release()
}

/** Platform seam of the probe runner: clocks, audio state, the communication device and recorders. */
internal interface HeadsetRouteProbePlatform : HeadsetRouteCommunicationApi {
    fun elapsedRealtimeMs(): Long
    fun wallClockMs(): Long
    /** Device-local time in the audioservice event-log format `MM-dd HH:mm:ss:SSS`. */
    fun localTime(wallClockMs: Long): String
    fun sleep(ms: Long)
    fun appUid(): Int
    fun audioMode(): Int
    fun hasRecordPermission(): Boolean
    fun inputDevices(): List<OpenWakeWordRouteDevice>
    /** `AudioDeviceInfo.getAddress()` of an input device (a platform port name such as `bottom`), "" when unknown. */
    fun inputAddress(device: OpenWakeWordRouteDevice): String
    /** Fresh `AudioManager.getCommunicationDevice()` read. */
    fun communicationDevice(): HeadsetRouteDevice?
    fun findCommunicationSink(route: OpenWakeWordSelectedRoute): HeadsetRouteCommunicationDevice?
    /** Registers a communication-device listener; null when the API is unavailable. */
    fun listenCommunicationDevice(onChange: (HeadsetRouteDevice?) -> Unit): AutoCloseable?
    fun openRecorder(): HeadsetRouteProbeRecorder
}

internal data class HeadsetRouteProbeTrial(
    val id: String,
    val scenario: String,
    val requestedRoute: String,
    val startCondition: String,
    val startOffsetMs: Long?,
    val delayedConsumptionMs: Long,
    val holdMs: Long? = null,
    val forcedActivationDeadlineMs: Long? = null,
)

internal data class HeadsetRouteProbeConfig(
    val schema: String,
    val version: Long,
    val readDeadlineMs: Long,
    val teardownDeadlineMs: Long,
    val maxFramesPerTrial: Int,
    val postClearObservationMs: Long,
    /** Address of the phone's own recording microphone; required when a trial requests `builtIn`. */
    val builtInMicrophoneAddress: String?,
    val trials: List<HeadsetRouteProbeTrial>,
) {
    companion object {
        fun fromMap(arguments: Any?): HeadsetRouteProbeConfig {
            val values = arguments as? Map<*, *>
                ?: throw IllegalArgumentException("probe configuration must be a map")
            val schema = values["schema"] as? String
                ?: throw IllegalArgumentException("probe schema is required")
            require(schema == HeadsetRouteProbeSchema.SCHEMA) {
                "unsupported probe schema"
            }
            val version = wholeNumber(values["version"], "version")
            require(version == HeadsetRouteProbeSchema.VERSION.toLong()) {
                "unsupported probe version"
            }
            val readDeadlineMs = wholeNumber(values["readDeadlineMs"], "readDeadlineMs")
            val teardownDeadlineMs = wholeNumber(
                values["teardownDeadlineMs"],
                "teardownDeadlineMs",
            )
            require(readDeadlineMs in 1..HeadsetRouteProbeSchema.MAX_READ_DEADLINE_MS) {
                "readDeadlineMs is outside its bound"
            }
            require(teardownDeadlineMs in 1..HeadsetRouteProbeSchema.MAX_TEARDOWN_DEADLINE_MS) {
                "teardownDeadlineMs is outside its bound"
            }
            val maxFramesPerTrial = wholeNumber(
                values["maxFramesPerTrial"],
                "maxFramesPerTrial",
            )
            require(maxFramesPerTrial in 1..HeadsetRouteProbeSchema.MAX_FRAMES_PER_TRIAL) {
                "maxFramesPerTrial is outside its bound"
            }
            val postClearObservationMs = wholeNumber(
                values["postClearObservationMs"],
                "postClearObservationMs",
            )
            require(postClearObservationMs in 1..HeadsetRouteProbeSchema.MAX_POST_CLEAR_OBSERVATION_MS) {
                "postClearObservationMs is outside its bound"
            }
            val rawTrials = values["trials"] as? List<*>
                ?: throw IllegalArgumentException("probe trials are required")
            require(rawTrials.isNotEmpty() && rawTrials.size <= HeadsetRouteProbeSchema.MAX_TRIALS) {
                "probe trial count is outside its bound"
            }
            val ids = mutableSetOf<String>()
            val trials = rawTrials.map { raw ->
                val trial = raw as? Map<*, *>
                    ?: throw IllegalArgumentException("probe trial must be a map")
                parseTrial(trial, ids)
            }
            val builtInMicrophoneAddress = values["builtInMicrophoneAddress"]?.let {
                require(it is String && it.isNotBlank() && it.length <= HeadsetRouteProbeSchema.MAX_ADDRESS_LENGTH) {
                    "builtInMicrophoneAddress must be a non-empty string within its bound"
                }
                it
            }
            require(
                builtInMicrophoneAddress != null ||
                    trials.none { it.requestedRoute == HeadsetRouteProbeSchema.ROUTE_BUILT_IN },
            ) { "builtInMicrophoneAddress is required for a builtIn trial" }
            return HeadsetRouteProbeConfig(
                schema,
                version,
                readDeadlineMs,
                teardownDeadlineMs,
                maxFramesPerTrial.toInt(),
                postClearObservationMs,
                builtInMicrophoneAddress,
                trials,
            )
        }

        private fun parseTrial(trial: Map<*, *>, ids: MutableSet<String>): HeadsetRouteProbeTrial {
            val id = trial["id"] as? String
                ?: throw IllegalArgumentException("probe trial id is required")
            val scenario = trial["scenario"] as? String
                ?: throw IllegalArgumentException("probe trial scenario is required")
            require(id.isNotBlank() && ids.add(id)) { "probe trial ids must be unique" }
            val route = trial["requestedRoute"] as? String
                ?: throw IllegalArgumentException("probe trial requestedRoute is required")
            require(
                route == HeadsetRouteProbeSchema.ROUTE_BUILT_IN ||
                    route == HeadsetRouteProbeSchema.ROUTE_BLUETOOTH_SCO,
            ) { "unsupported trial route" }
            val startCondition = trial["startCondition"] as? String
                ?: throw IllegalArgumentException("probe trial startCondition is required")
            val startOffsetMs = trial["startOffsetMs"]?.let { wholeNumber(it, "startOffsetMs") }
            when (startCondition) {
                HeadsetRouteProbeSchema.START_AFTER_CLEAR_OFFSET -> require(
                    startOffsetMs in HeadsetRouteProbeSchema.START_OFFSETS_MS,
                ) { "startOffsetMs must be one of ${HeadsetRouteProbeSchema.START_OFFSETS_MS}" }
                HeadsetRouteProbeSchema.START_RELEASE_EDGE,
                HeadsetRouteProbeSchema.START_OBSERVATION_WINDOW_END,
                -> require(startOffsetMs == null) {
                    "startOffsetMs applies only to afterClearOffset"
                }
                else -> throw IllegalArgumentException("unsupported trial startCondition")
            }
            val delayedConsumptionMs = wholeNumber(
                trial["delayedConsumptionMs"],
                "delayedConsumptionMs",
            )
            require(delayedConsumptionMs <= HeadsetRouteProbeSchema.MAX_DELAYED_CONSUMPTION_MS) {
                "delayedConsumptionMs is outside its bound"
            }
            val holdMs = trial["holdMs"]?.let { wholeNumber(it, "holdMs") }
            require(holdMs == null || holdMs in 1..HeadsetRouteProbeSchema.MAX_HOLD_MS) {
                "holdMs is outside its bound"
            }
            val forcedDeadlineMs = trial["forcedActivationDeadlineMs"]?.let {
                wholeNumber(it, "forcedActivationDeadlineMs")
            }
            if (forcedDeadlineMs != null) {
                require(forcedDeadlineMs in HeadsetRouteProbeSchema.FORCED_ACTIVATION_DEADLINES_MS) {
                    "forcedActivationDeadlineMs must be one of " +
                        "${HeadsetRouteProbeSchema.FORCED_ACTIVATION_DEADLINES_MS}"
                }
                require(route == HeadsetRouteProbeSchema.ROUTE_BLUETOOTH_SCO) {
                    "forced activation expiry needs a bluetoothSco trial"
                }
                require(holdMs == null) { "a forced activation expiry trial takes no holdMs" }
            }
            return HeadsetRouteProbeTrial(
                id,
                scenario,
                route,
                startCondition,
                startOffsetMs,
                delayedConsumptionMs,
                holdMs,
                forcedDeadlineMs,
            )
        }

        private fun wholeNumber(value: Any?, name: String): Long {
            val number = value as? Number
                ?: throw IllegalArgumentException("$name must be an integer")
            val result = number.toLong()
            require(result.toDouble() == number.toDouble() && result >= 0) {
                "$name must be a non-negative integer"
            }
            return result
        }
    }
}

/**
 * Elapsed-realtime event log of one trial. Every offset is from the trial's origin: the
 * request call, or the recorder start call for a trial without a route request. It derives
 * the connect, loss and release edges of the headset route from communication-device reads.
 */
internal class HeadsetRouteEventLog(
    private val originMs: Long,
    private val originWallClockMs: Long,
    private val originLocalTime: String,
    private val originEvent: String,
    private val routeRequested: Boolean,
) {
    private val events = mutableListOf<Map<String, Any?>>()
    private var eventsDropped = 0
    private var closeAtMs: Long? = null
    private var requestReadSco: Boolean? = null
    private var requestedAtMs: Long? = null
    private var scoReadSinceRequest = false
    private var clearAtMs: Long? = null
    private var observationMs: Long? = null
    private var connectEdgeAtMs: Long? = null
    private var lossEdgeAtMs: Long? = null
    private var releaseEdgeAtMs: Long? = null
    private var lateConnectAtMs: Long? = null
    private var lastCallbackAfterClearAtMs: Long? = null
    private var nextTrialOriginAtMs: Long? = null

    val origin: Long get() = originMs

    /**
     * The next trial's origin inside this window. Reads after it are still logged, but no edge or
     * post-clear fact is derived from them: they may belong to the next trial's request.
     */
    @Synchronized
    fun recordNextTrialOrigin(atMs: Long, trialId: String) {
        if (nextTrialOriginAtMs == null) nextTrialOriginAtMs = atMs
        record("nextTrialOrigin", atMs, mapOf("trialId" to trialId))
    }

    @Synchronized
    fun record(name: String, atMs: Long, fields: Map<String, Any?> = emptyMap()) {
        if (events.size >= HeadsetRouteProbeSchema.MAX_EVENTS_PER_TRIAL) {
            eventsDropped++
            return
        }
        events.add(linkedMapOf<String, Any?>("event" to name, "offsetMs" to atMs - originMs) + fields)
    }

    /** The `getCommunicationDevice()` read taken just before the request call. */
    @Synchronized
    fun recordRequestRead(atMs: Long, read: HeadsetRouteRead) {
        requestReadSco = if (read.failed) null else read.device?.isBluetoothSco == true
        record("requestRead", atMs, read.fields())
    }

    @Synchronized
    fun recordRequest(atMs: Long, sinkType: Int) {
        requestedAtMs = atMs
        record("request", atMs, mapOf("deviceType" to sinkType))
    }

    @Synchronized
    fun recordClear(atMs: Long, observationMs: Long) {
        clearAtMs = atMs
        this.observationMs = observationMs
        closeAtMs = atMs + observationMs
        record("clear", atMs)
    }

    /**
     * A communication-device read: [fromCallback] for a listener callback with its fresh read,
     * otherwise a direct read (after the clear call, or at a built-in recorder start).
     */
    @Synchronized
    fun recordCommunicationRead(
        name: String,
        atMs: Long,
        callbackDevice: HeadsetRouteDevice?,
        read: HeadsetRouteRead,
        fromCallback: Boolean,
    ) {
        val fields = if (fromCallback) {
            mapOf("callbackDeviceType" to callbackDevice?.type) + read.fields()
        } else {
            read.fields()
        }
        record(name, atMs, fields)
        if (!routeRequested || requestedAtMs == null || read.failed || nextTrialOriginAtMs != null) return
        val sco = read.device?.isBluetoothSco == true
        if (sco) scoReadSinceRequest = true
        if (!fromCallback) return
        val cleared = clearAtMs
        if (cleared == null) {
            if (sco && requestReadSco == false && connectEdgeAtMs == null) {
                connectEdgeAtMs = atMs
                record("connectEdge", atMs)
            } else if (!sco && connectEdgeAtMs != null && lossEdgeAtMs == null) {
                lossEdgeAtMs = atMs
                record("lossEdge", atMs)
            }
            return
        }
        lastCallbackAfterClearAtMs = atMs
        if (sco && connectEdgeAtMs == null && lateConnectAtMs == null) {
            lateConnectAtMs = atMs
            record("lateConnect", atMs)
        }
        if (!sco && scoReadSinceRequest && releaseEdgeAtMs == null) {
            releaseEdgeAtMs = atMs
            record("releaseEdge", atMs)
        }
    }

    @Synchronized
    fun releaseEdgeObserved(): Boolean = releaseEdgeAtMs != null

    @Synchronized
    fun connectEdgeObserved(): Boolean = connectEdgeAtMs != null

    @Synchronized
    fun isOpenAt(atMs: Long): Boolean = closeAtMs.let { it == null || atMs <= it }

    @Synchronized
    fun closeAt(atMs: Long) {
        if (closeAtMs == null) closeAtMs = atMs
    }

    @Synchronized
    fun closesAt(): Long? = closeAtMs

    private fun offset(atMs: Long?): Long? = atMs?.let { it - originMs }

    @Synchronized
    fun originSnapshot(): Map<String, Any?> = mapOf(
        "event" to originEvent,
        "elapsedRealtimeMs" to originMs,
        "wallClockMs" to originWallClockMs,
        "localTime" to originLocalTime,
    )

    @Synchronized
    fun eventsSnapshot(): Map<String, Any?> = mapOf(
        "events" to events.toList(),
        "eventsDropped" to eventsDropped,
    )

    @Synchronized
    fun edgesSnapshot(): Map<String, Any?> = mapOf(
        "requestReadSco" to requestReadSco,
        "connectEdgeMs" to offset(connectEdgeAtMs),
        "lossEdgeMs" to offset(lossEdgeAtMs),
        "clearMs" to offset(clearAtMs),
        "releaseEdgeMs" to offset(releaseEdgeAtMs),
    )

    @Synchronized
    fun postClearSnapshot(): Map<String, Any?> {
        val cleared = clearAtMs
            ?: return mapOf("status" to "notCleared", "observationMs" to null)
        val release = releaseEdgeAtMs
        val late = lateConnectAtMs
        return mapOf(
            "status" to if (release != null) "releaseEdge" else "noEdge",
            "observationMs" to observationMs,
            "windowEndMs" to offset(closeAtMs),
            "releaseEdgeAfterClearMs" to release?.let { it - cleared },
            "lastCallbackAfterClearMs" to lastCallbackAfterClearAtMs?.let { it - cleared },
            "lateConnectAfterClearMs" to late?.let { it - cleared },
            "dropAfterLateConnect" to (late != null && release != null && release >= late),
            "nextTrialOriginAfterClearMs" to nextTrialOriginAtMs?.let { it - cleared },
        )
    }
}

/** A fresh `getCommunicationDevice()` read; [failed] when the read threw. */
internal data class HeadsetRouteRead(val device: HeadsetRouteDevice?, val failed: Boolean = false) {
    fun fields(): Map<String, Any?> = if (failed) {
        mapOf("readDeviceType" to null, "readFailed" to true)
    } else {
        mapOf("readDeviceType" to device?.type, "readDeviceId" to device?.id)
    }
}

/** Delivers communication-device callbacks to every trial log whose window is still open. */
internal class HeadsetRouteCommunicationJournal {
    private val logs = mutableListOf<HeadsetRouteEventLog>()

    @Synchronized
    fun open(log: HeadsetRouteEventLog, atMs: Long, trialId: String) {
        logs.filter { it.isOpenAt(atMs) }.forEach { it.recordNextTrialOrigin(atMs, trialId) }
        logs.add(log)
    }

    @Synchronized
    fun onCommunicationDeviceChanged(
        atMs: Long,
        callbackDevice: HeadsetRouteDevice?,
        read: HeadsetRouteRead,
    ) {
        logs.filter { it.isOpenAt(atMs) }.forEach {
            it.recordCommunicationRead("communicationDeviceChanged", atMs, callbackDevice, read, true)
        }
    }

    @Synchronized
    fun lastWindowEndMs(): Long? = logs.mapNotNull { it.closesAt() }.maxOrNull()
}

private data class HeadsetRouteClearMark(
    val trialId: String,
    val atMs: Long,
    val log: HeadsetRouteEventLog,
)

internal class HeadsetRouteHoldEvidence {
    private var firstNonSilentMs: Long? = null
    private var previousMs = 0L
    private var previousSilent = true
    private var observedSilenceMs = 0L
    private var frames = 0

    fun record(elapsedMs: Long, nonSilent: Boolean) {
        if (frames > 0 && previousSilent) observedSilenceMs += elapsedMs - previousMs
        if (nonSilent && firstNonSilentMs == null) firstNonSilentMs = elapsedMs
        previousMs = elapsedMs
        previousSilent = !nonSilent
        frames++
    }

    fun result(requestedMs: Long, elapsedMs: Long?): Map<String, Any?> = mapOf(
        "requestedMs" to requestedMs,
        "elapsedMs" to elapsedMs,
        "firstNonSilentMs" to firstNonSilentMs,
        "observedSilentIntervalMs" to observedSilenceMs,
        "observedFrames" to frames,
    )
}

/** Mutable evidence of one trial; [result] renders the metadata-only result row. */
private class HeadsetRouteTrialRecord(val trial: HeadsetRouteProbeTrial, private val postClearObservationMs: Long) {
    @Volatile
    var log: HeadsetRouteEventLog? = null
    var status = "completed"
    var reason: String? = null
    var start: Map<String, Any?> = mapOf("status" to "notStarted")
    var previousClearAtMs: Long? = null
    var request: Map<String, Any?> = if (trial.requestedRoute == HeadsetRouteProbeSchema.ROUTE_BUILT_IN) {
        outcome("notRequired", "routeNotRequested")
    } else {
        outcome("notAttempted", "notStarted")
    }
    var recorder = outcome("notAttempted", "notStarted")
    var readiness = outcome("notMeasured", "notStarted")
    var clientFormat = outcome("notMeasured", "notStarted")
    val counter = HeadsetRouteReadCounter(HeadsetRouteProbeSchema.FRAME_BYTES)
    var silencingMeasured = false
    val holdEvidence = HeadsetRouteHoldEvidence()
    var holdElapsedMs: Long? = null
    var readerTeardown = outcome("notRequired", "recorderNotOpened")
    var routeRelease: Map<String, Any?> = mapOf(
        "status" to "notRequired",
        "source" to "AudioManager.clearCommunicationDevice",
        "reason" to "routeNotRequested",
    )
    var actualInput: Map<String, Any?> = mapOf(
        "status" to "absent",
        "source" to "AudioRecord.routedDevice",
        "present" to false,
        "type" to null,
        "matchesRequestedRoute" to false,
    )
    var communicationSink: Map<String, Any?> = mapOf(
        "status" to "notMeasured",
        "source" to "AudioManager.communicationDevice",
    )
    var forcedExpiry: Map<String, Any?>? = trial.forcedActivationDeadlineMs?.let {
        mapOf("deadlineMs" to it, "status" to "notReached")
    }
    var stoppedByOperator = false
    var clearMark: HeadsetRouteClearMark? = null

    fun fail(why: String) {
        status = "failed"
        reason = why
    }

    fun suspend(why: String) {
        status = "suspended"
        reason = why
        readiness = outcome("blocked", why)
    }

    fun result(): Map<String, Any?> {
        val trialLog = log
        val silencing = if (silencingMeasured) {
            mapOf(
                "status" to "measured",
                "offsetOrigin" to trialLog?.originSnapshot()?.get("event"),
                "frames" to counter.frames,
                "nonSilentFrames" to counter.nonSilentFrames,
                "maxAbsSample" to counter.maxAbsSample,
                "firstCrossingMs" to HeadsetRouteProbeSchema.CROSSING_THRESHOLDS
                    .associate { it.toString() to counter.firstCrossingMs[it] },
                "firstNonSilentMs" to counter.firstCrossingMs[1],
                "receivedFrames" to counter.receivedFrames,
                "silentFrames" to counter.silentFrames,
                "discardedFrames" to counter.discardedFrames,
            )
        } else {
            outcome("notMeasured", reason ?: "recorderNotStarted")
        }
        val startResult = start + mapOf(
            "previousClearOffsetMs" to if (trialLog != null && previousClearAtMs != null) {
                previousClearAtMs!! - trialLog.origin
            } else {
                null
            },
        )
        return mapOf(
            "id" to trial.id,
            "scenario" to trial.scenario,
            "requestedRoute" to trial.requestedRoute,
            "status" to status,
            "reason" to reason,
            "start" to startResult,
            "origin" to (trialLog?.originSnapshot() ?: mapOf("event" to null)),
            "eventLog" to (trialLog?.eventsSnapshot() ?: mapOf("events" to emptyList<Any>(), "eventsDropped" to 0)),
            "edges" to (trialLog?.edgesSnapshot() ?: emptyMap<String, Any?>()),
            "postClear" to (trialLog?.postClearSnapshot()
                ?: mapOf("status" to "notCleared", "observationMs" to null)),
            "forcedExpiry" to forcedExpiry,
            "request" to request,
            "recorder" to recorder,
            "readiness" to readiness,
            "clientFormat" to clientFormat,
            "silencing" to silencing,
            "hold" to trial.holdMs?.let {
                holdEvidence.result(it, holdElapsedMs) + ("firstNonSilentMs" to counter.firstCrossingMs[1])
            },
            "readerTeardown" to readerTeardown,
            "routeRelease" to routeRelease,
            "actualInput" to actualInput,
            "communicationSink" to communicationSink,
            "playback" to mapOf(
                "status" to "notObserved",
                "scenario" to trial.scenario,
                "destination" to "operatorMustRecordSeparately",
                "delayedConsumptionMs" to trial.delayedConsumptionMs,
            ),
            "stoppedByOperator" to stoppedByOperator,
            "postClearObservationMs" to postClearObservationMs,
        )
    }
}

private fun outcome(status: String, reason: String): Map<String, Any?> =
    mapOf("status" to status, "reason" to reason)

internal class HeadsetRouteProbeRunner(
    private val platform: HeadsetRouteProbePlatform,
    private val config: HeadsetRouteProbeConfig,
    private val shouldStop: () -> Boolean = { false },
) {
    private fun now(): Long = platform.elapsedRealtimeMs()

    fun run(): Map<String, Any?> {
        val inputDevices = try {
            platform.inputDevices()
        } catch (error: Throwable) {
            return unavailableResult(error::class.java.simpleName)
        }
        val runSink = communicationSink()
        val journal = HeadsetRouteCommunicationJournal()
        val subscription = try {
            platform.listenCommunicationDevice { device ->
                val at = now()
                journal.onCommunicationDeviceChanged(at, device, freshRead())
            }
        } catch (error: Throwable) {
            null
        }
        val records = mutableListOf<HeadsetRouteTrialRecord>()
        try {
            var previousClear: HeadsetRouteClearMark? = null
            for (trial in config.trials) {
                val record = HeadsetRouteTrialRecord(trial, config.postClearObservationMs)
                records += record
                if (shouldStop()) {
                    record.stoppedByOperator = true
                    record.fail("operatorStop")
                    continue
                }
                record.start = awaitStart(trial, previousClear)
                record.previousClearAtMs = previousClear?.atMs
                runTrial(record, inputDevices, journal)
                record.clearMark?.let { previousClear = it }
            }
            journal.lastWindowEndMs()?.let { end -> waitUntil(end) { false } }
        } finally {
            try { subscription?.close() } catch (_: Throwable) { }
        }
        val trials = records.map { it.result() }
        return mapOf(
            "schema" to HeadsetRouteProbeSchema.RESULT_SCHEMA,
            "version" to HeadsetRouteProbeSchema.RESULT_VERSION,
            "fixtureVersion" to config.version,
            "status" to "completed",
            "metadataOnly" to true,
            "pcmRetained" to false,
            "transcriptRetained" to false,
            "appUid" to platform.appUid(),
            "postClearObservationMs" to config.postClearObservationMs,
            "communicationListener" to if (subscription != null) {
                mapOf("status" to "registered", "source" to "AudioManager.OnCommunicationDeviceChangedListener")
            } else {
                mapOf("status" to "unavailable", "source" to "AudioManager.OnCommunicationDeviceChangedListener")
            },
            "communicationSink" to runSink,
            "trials" to trials,
            "systemRecognizerTeardown" to recognizerTeardown(),
            "cleanup" to mapOf(
                "status" to "completed",
                "routeRequestReleased" to trials.all { trial ->
                    val release = trial["routeRelease"] as? Map<*, *>
                    release?.get("status") in setOf("released", "notRequired", "unsupported")
                },
            ),
        )
    }

    /** Sleeps in short steps until [deadlineMs], [done] or an operator stop; true when stopped. */
    private fun waitUntil(deadlineMs: Long, done: () -> Boolean): Boolean {
        while (!done() && now() < deadlineMs) {
            if (shouldStop()) return true
            platform.sleep(minOf(HeadsetRouteProbeSchema.WAIT_POLL_MS, deadlineMs - now()).coerceAtLeast(1))
        }
        return false
    }

    private fun awaitStart(
        trial: HeadsetRouteProbeTrial,
        previous: HeadsetRouteClearMark?,
    ): Map<String, Any?> {
        val base = mapOf(
            "condition" to trial.startCondition,
            "offsetMs" to trial.startOffsetMs,
        )
        if (previous == null) {
            return base + mapOf(
                "status" to "noPreviousClear",
                "waitedMs" to 0L,
                "previousClearTrialId" to null,
            )
        }
        val began = now()
        val status = when (trial.startCondition) {
            HeadsetRouteProbeSchema.START_RELEASE_EDGE -> {
                val stopped = waitUntil(previous.atMs + config.postClearObservationMs) {
                    previous.log.releaseEdgeObserved()
                }
                when {
                    previous.log.releaseEdgeObserved() -> "releaseEdge"
                    stopped -> "stopped"
                    else -> "noEdge"
                }
            }
            // The previous trial's whole post-clear window, so its window is not cut by this request.
            HeadsetRouteProbeSchema.START_OBSERVATION_WINDOW_END -> {
                val stopped = waitUntil(previous.atMs + config.postClearObservationMs) { false }
                if (stopped) "stopped" else "windowEnded"
            }
            else -> {
                val stopped = waitUntil(previous.atMs + requireNotNull(trial.startOffsetMs)) { false }
                if (stopped) "stopped" else "offsetElapsed"
            }
        }
        return base + mapOf(
            "status" to status,
            "waitedMs" to now() - began,
            "previousClearTrialId" to previous.trialId,
        )
    }

    private fun selectRoute(
        trial: HeadsetRouteProbeTrial,
        inputDevices: List<OpenWakeWordRouteDevice>,
    ): OpenWakeWordSelectedRoute = if (trial.requestedRoute == HeadsetRouteProbeSchema.ROUTE_BUILT_IN) {
        // A phone can list several built-in microphones (bottom and back); the fixture names the
        // one wake and tap-to-talk record from, so the trial neither guesses nor takes the first.
        val address = requireNotNull(config.builtInMicrophoneAddress)
        val builtIns = inputDevices.filter {
            it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC && platform.inputAddress(it) == address
        }
        if (builtIns.size != 1) {
            throw OpenWakeWordRouteFailure(
                "OWW_ROUTE_UNAVAILABLE",
                "builtInInputCount:${builtIns.size}",
            )
        }
        OpenWakeWordSelectedRoute(
            HeadsetRouteProbeSchema.ROUTE_BUILT_IN,
            builtIns.single(),
            HeadsetRouteProbeSchema.SAMPLE_RATE,
        )
    } else {
        OpenWakeWordRouteSelector.select(
            OpenWakeWordInputRouteRequest(
                HeadsetRouteProbeSchema.ROUTE_BLUETOOTH_SCO,
                null,
                HeadsetRouteProbeSchema.SAMPLE_RATE,
            ),
            inputDevices,
        )
    }

    private fun runTrial(
        record: HeadsetRouteTrialRecord,
        inputDevices: List<OpenWakeWordRouteDevice>,
        journal: HeadsetRouteCommunicationJournal,
    ) {
        val trial = record.trial
        val route = try {
            selectRoute(trial, inputDevices)
        } catch (error: OpenWakeWordRouteFailure) {
            record.fail(error.message)
            record.communicationSink = communicationSink()
            return
        }
        if (!HeadsetRouteProbeEligibility.isNormalMode(platform.audioMode())) {
            record.suspend("nonNormalAudioMode")
            return
        }
        if (!platform.hasRecordPermission()) {
            record.fail("recordAudioPermissionMissing")
            return
        }
        val requestsRoute = trial.requestedRoute == HeadsetRouteProbeSchema.ROUTE_BLUETOOTH_SCO
        val lease = HeadsetRouteCommunicationLease(platform)
        val admission = HeadsetRouteProbeRecorderAdmission<HeadsetRouteProbeRecorder>(platform::audioMode)
        var recorder: HeadsetRouteProbeRecorder? = null
        var holdStarted: Long? = null
        try {
            if (requestsRoute && !requestRoute(record, route, lease, journal)) return
            val opened = admission.open { platform.openRecorder() } ?: run {
                record.suspend("nonNormalAudioMode")
                return
            }
            recorder = opened
            record.recorder = outcome("accepted", "audioRecordCreated")
            check(opened.initialized) { "audio record is not initialized" }
            check(opened.setPreferredDevice(route.device)) { "preferred input rejected" }
            opened.listenRouting { device ->
                record.log?.record("recorderRouteChanged", now(), mapOf("deviceType" to device?.type, "deviceId" to device?.id))
            }
            if (!requestsRoute) {
                val readAt = now()
                val read = freshRead()
                val origin = now()
                val log = newLog(origin, "recorderStart", routeRequested = false)
                journal.open(log, origin, trial.id)
                record.log = log
                log.recordCommunicationRead("communicationDeviceRead", readAt, null, read, false)
                log.record("recorderStart", origin)
            } else {
                requireNotNull(record.log).record("recorderStart", now())
            }
            val log = requireNotNull(record.log)
            opened.startRecording()
            record.readiness = if (opened.recording) {
                outcome("ready", "recording")
            } else {
                outcome("failed", "recordingStateNotActive")
            }
            record.clientFormat = mapOf(
                "status" to "measured",
                "sampleRate" to opened.sampleRate,
                "channelCount" to opened.channelCount,
                "encoding" to opened.encoding,
                "frameSamples" to HeadsetRouteProbeSchema.FRAME_SAMPLES,
            )
            val routed = opened.routedDevice()
            log.record("recorderRoutedDevice", now(), mapOf("deviceType" to routed?.type, "deviceId" to routed?.id))
            record.actualInput = inputEvidence(routed, route)
            record.silencingMeasured = true
            val holdStart = now()
            holdStarted = holdStart
            readLoop(record, opened, admission, log.origin, holdStart)
            trial.forcedActivationDeadlineMs?.let { deadline ->
                val stopAt = now()
                log.record("forcedExpiry", stopAt, mapOf("deadlineMs" to deadline))
                record.forcedExpiry = mapOf(
                    "deadlineMs" to deadline,
                    "status" to if (log.connectEdgeObserved()) "connectedBeforeDeadline" else "expiredBeforeConnect",
                    "stopRequestMs" to stopAt - log.origin,
                    "connectEdgeBeforeStop" to log.connectEdgeObserved(),
                )
            }
        } catch (error: Throwable) {
            if (record.request["status"] == "notAttempted") {
                record.request = outcome("failed", error::class.java.simpleName)
            } else if (record.readiness["status"] == "notMeasured") {
                record.readiness = outcome("failed", error::class.java.simpleName)
            }
            if (record.status == "completed") record.fail(error::class.java.simpleName)
        } finally {
            record.holdElapsedMs = holdStarted?.let { now() - it }
            recorder?.let { teardown(record, it) }
            val log = record.log
            if (lease.acquired) {
                val clearAt = now()
                log?.recordClear(clearAt, config.postClearObservationMs)
                record.routeRelease = lease.release()
                log?.recordCommunicationRead("clearRead", now(), null, freshRead(), false)
                if (log != null) record.clearMark = HeadsetRouteClearMark(trial.id, clearAt, log)
            } else if (requestsRoute) {
                record.routeRelease = lease.release()
            }
            log?.closeAt(now())
            record.communicationSink = communicationSink()
            record.stoppedByOperator = shouldStop()
        }
        when (record.readiness["status"]) {
            "suspended" -> record.status = "suspended"
            "failed" -> if (record.status == "completed") record.fail(record.readiness["reason"] as String)
        }
    }

    /** Requests the SCO communication device; the request call is the trial's origin. */
    private fun requestRoute(
        record: HeadsetRouteTrialRecord,
        route: OpenWakeWordSelectedRoute,
        lease: HeadsetRouteCommunicationLease,
        journal: HeadsetRouteCommunicationJournal,
    ): Boolean {
        if (!platform.supported) {
            record.request = mapOf(
                "status" to "unsupported",
                "source" to "AudioManager.setCommunicationDevice",
                "reason" to "requiresApi31",
            )
            record.fail("requiresApi31")
            return false
        }
        val sink = platform.findCommunicationSink(route)
        if (sink == null) {
            record.request = outcome("failed", "communicationSinkUnavailable")
            record.fail("communicationSinkUnavailable")
            return false
        }
        val readAt = now()
        val read = freshRead()
        val origin = now()
        val log = newLog(origin, "request", routeRequested = true)
        journal.open(log, origin, record.trial.id)
        record.log = log
        log.recordRequestRead(readAt, read)
        log.recordRequest(origin, sink.type)
        record.request = lease.request(sink)
        log.record("requestReturned", now(), mapOf("status" to record.request["status"]))
        if (record.request["status"] != "accepted") {
            record.fail(record.request["reason"] as? String ?: "communicationDeviceRequestRejected")
            return false
        }
        if (!HeadsetRouteProbeEligibility.isNormalMode(platform.audioMode())) {
            record.suspend("nonNormalAudioMode")
            return false
        }
        return true
    }

    private fun readLoop(
        record: HeadsetRouteTrialRecord,
        recorder: HeadsetRouteProbeRecorder,
        admission: HeadsetRouteProbeRecorderAdmission<HeadsetRouteProbeRecorder>,
        originMs: Long,
        holdStart: Long,
    ) {
        val trial = record.trial
        val bytes = ByteArray(HeadsetRouteProbeSchema.FRAME_BYTES)
        fun active(): Boolean {
            val now = now()
            val forced = trial.forcedActivationDeadlineMs
            return when {
                forced != null -> now - originMs < forced
                trial.holdMs != null -> now - holdStart < trial.holdMs
                else -> now - originMs < config.readDeadlineMs &&
                    record.counter.frames < config.maxFramesPerTrial
            }
        }
        while (!shouldStop() && active()) {
            val count = admission.read { recorder.read(bytes) }
            if (count == null) {
                record.readiness = outcome("suspended", "nonNormalAudioMode")
                return
            }
            if (count < 0) {
                record.readiness = outcome("failed", "audioReadError:$count")
                return
            }
            val offset = now() - originMs
            val previousNonSilentFrames = record.counter.nonSilentFrames
            record.counter.record(bytes, count, offset)
            if (count == bytes.size) {
                if (trial.holdMs != null) {
                    record.holdEvidence.record(offset, record.counter.nonSilentFrames > previousNonSilentFrames)
                }
                if (trial.delayedConsumptionMs > 0) platform.sleep(trial.delayedConsumptionMs)
            } else {
                Thread.yield()
            }
        }
    }

    private fun teardown(record: HeadsetRouteTrialRecord, recorder: HeadsetRouteProbeRecorder) {
        val started = now()
        record.log?.record("stopRequest", started)
        try { recorder.stop() } catch (_: Throwable) { }
        val released = try {
            recorder.release()
            true
        } catch (_: Throwable) {
            false
        }
        val elapsed = now() - started
        record.log?.record("readerReleased", now(), mapOf("released" to released))
        record.readerTeardown = mapOf(
            "status" to when {
                !released -> "releaseFailed"
                elapsed > config.teardownDeadlineMs -> "deadlineExceeded"
                else -> "released"
            },
            "releaseEvidence" to "AudioRecord.release returned",
            "deadlineMs" to config.teardownDeadlineMs,
            "elapsedMs" to elapsed,
        )
    }

    private fun newLog(origin: Long, originEvent: String, routeRequested: Boolean): HeadsetRouteEventLog {
        val wall = platform.wallClockMs()
        return HeadsetRouteEventLog(origin, wall, platform.localTime(wall), originEvent, routeRequested)
    }

    private fun freshRead(): HeadsetRouteRead = try {
        HeadsetRouteRead(platform.communicationDevice())
    } catch (_: Throwable) {
        HeadsetRouteRead(null, failed = true)
    }

    private fun unavailableResult(reason: String): Map<String, Any?> = mapOf(
        "schema" to HeadsetRouteProbeSchema.RESULT_SCHEMA,
        "version" to HeadsetRouteProbeSchema.RESULT_VERSION,
        "fixtureVersion" to config.version,
        "status" to "unavailable",
        "metadataOnly" to true,
        "pcmRetained" to false,
        "transcriptRetained" to false,
        "reason" to reason,
        "communicationSink" to mapOf(
            "status" to "unavailable",
            "source" to "AudioManager.communicationDevice",
            "reason" to reason,
        ),
        "trials" to emptyList<Map<String, Any?>>(),
        "systemRecognizerTeardown" to recognizerTeardown(),
        "cleanup" to mapOf("status" to "completed", "routeRequestReleased" to true),
    )

    private fun recognizerTeardown(): Map<String, Any?> = mapOf(
        "status" to "releaseUnavailable",
        "releaseEvidence" to "unavailable",
        "reason" to "public SpeechRecognizer API has no hardware-release acknowledgement",
    )

    private fun communicationSink(): Map<String, Any?> {
        if (!platform.supported) {
            return mapOf(
                "status" to "unavailable",
                "source" to "AudioManager.communicationDevice",
                "reason" to "requiresApi31",
            )
        }
        val device = try {
            platform.communicationDevice()
        } catch (error: Throwable) {
            return mapOf(
                "status" to "unavailable",
                "source" to "AudioManager.communicationDevice",
                "reason" to error::class.java.simpleName,
            )
        }
        return mapOf(
            "status" to if (device == null) "absent" else "measured",
            "source" to "AudioManager.communicationDevice",
            "present" to (device != null),
            "type" to device?.type,
        )
    }

    private fun inputEvidence(
        device: HeadsetRouteDevice?,
        selectedRoute: OpenWakeWordSelectedRoute,
    ): Map<String, Any?> = mapOf(
        "status" to if (device == null) "absent" else "measured",
        "source" to "AudioRecord.routedDevice",
        "present" to (device != null),
        "type" to device?.type,
        "matchesRequestedRoute" to (device != null && device.id == selectedRoute.device.id),
    )
}
