package io.github.tensorlord.rubato

import android.content.Context
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.math.round

private const val LOG_TAG = "OpenWakeWord"

/**
 * Native bridge for the owner-trained personal LiteRT wake runtime. The
 * caller-supplied private manifest is validated before any interpreter opens.
 *
 * The owner thread is the only thread allowed to touch interpreters or stream
 * buffers. Dart-fed calls admit at most eight frames; the optional native
 * AudioRecord path uses a separate capacity-one handoff. Both report only
 * bounded score/timing/counter metadata over the EventChannel. PCM is never
 * logged or included in an error/event payload.
 */
object OpenWakeWordChannel {
    const val CHANNEL_NAME = "rubato/openwakeword"
    const val EVENT_CHANNEL_NAME = "rubato/openwakeword/events"

    private var registeredMessenger: BinaryMessenger? = null
    private var channel: OpenWakeWordChannelRuntime? = null
    private val sourceOwnership = SharedCaptureSourceOwnership.instance

    fun register(messenger: BinaryMessenger, context: Context) {
        if (registeredMessenger === messenger) return
        registeredMessenger = messenger
        channel?.shutdown()
        val runtime = OpenWakeWordChannelRuntime(context.applicationContext, sourceOwnership = sourceOwnership)
        channel = runtime

        EventChannel(messenger, EVENT_CHANNEL_NAME).setStreamHandler(
            object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    runtime.setEventSink(events)
                }

                override fun onCancel(arguments: Any?) {
                    runtime.setEventSink(null)
                }
            },
        )
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                "initialize" -> runtime.initialize(result, call.arguments)
                "claimFrameFedCapture" -> runtime.claimFrameFedCapture(result)
                "acceptFrame" -> runtime.acceptFrame(call.arguments, result)
                "startCapture" -> runtime.startCapture(call.arguments, result)
                "stopCapture" -> runtime.stopCapture(result)
                "awaitCaptureReaderExit" -> runtime.awaitCaptureReaderExit(result)
                "runRouteProbe" -> runtime.runRouteProbe(call.arguments, result)
                "stopRouteProbe" -> runtime.stopRouteProbe(result)
                // reset is a FIFO barrier: already admitted work drains first.
                "reset" -> runtime.reset(result)
                "dispose" -> runtime.dispose(result)
                "metrics" -> runtime.metrics(result)
                else -> runtime.notImplemented(result)
            }
        }
    }
}

internal object OpenWakeWordError {
    const val CAPTURE = "OWW_CAPTURE"
    const val BAD_FRAME = "OWW_BAD_FRAME"
    const val NOT_INITIALIZED = "OWW_NOT_INITIALIZED"
    const val MODEL_LOAD = "OWW_MODEL_LOAD"
    const val INFERENCE = "OWW_INFERENCE"
    const val DISPOSED = "OWW_DISPOSED"
    const val BACKPRESSURE = "OWW_BACKPRESSURE"
    const val ROUTE_UNAVAILABLE = "OWW_ROUTE_UNAVAILABLE"
    const val ROUTE_SELECTION = "OWW_ROUTE_SELECTION"

    /** The command route lifecycle does not admit a wake start now; a later admission offer retries it. */
    const val WAKE_NOT_ADMITTED = "OWW_WAKE_NOT_ADMITTED"
}

internal const val BLUETOOTH_SCO_ROUTE_KIND = "bluetoothSco"
internal const val ROUTE_SELECTION_FAILURE_PREFIX = "route-selection:"

internal data class OpenWakeWordInputRouteRequest(
    val kind: String,
    val deviceId: Int?,
    val sampleRate: Int,
)

/** A current-run input device snapshot. It deliberately contains no address. */
internal data class OpenWakeWordRouteDevice(
    val id: Int,
    val type: Int,
    val advertisedSampleRates: IntArray,
    val deviceInfo: android.media.AudioDeviceInfo? = null,
) {
    fun isBluetoothSco(): Boolean = type == android.media.AudioDeviceInfo.TYPE_BLUETOOTH_SCO
}

internal data class OpenWakeWordSelectedRoute(
    val kind: String,
    val device: OpenWakeWordRouteDevice,
    val sampleRate: Int,
)

internal class OpenWakeWordRouteFailure(
    val code: String,
    override val message: String,
) : Exception(message)

internal object OpenWakeWordRouteSelector {
    fun select(
        request: OpenWakeWordInputRouteRequest,
        devices: List<OpenWakeWordRouteDevice>,
    ): OpenWakeWordSelectedRoute {
        if (request.kind != BLUETOOTH_SCO_ROUTE_KIND || request.sampleRate != 16_000) {
            throw OpenWakeWordRouteFailure(
                OpenWakeWordError.ROUTE_UNAVAILABLE,
                "requested input route is unavailable",
            )
        }
        val matching = if (request.deviceId != null) {
            val idMatches = devices.filter { it.id == request.deviceId }
            if (idMatches.size != 1 || !idMatches.single().isBluetoothSco()) {
                throw OpenWakeWordRouteFailure(
                    OpenWakeWordError.ROUTE_UNAVAILABLE,
                    "requested Bluetooth SCO input is stale, wrong, or ambiguous",
                )
            }
            idMatches
        } else {
            devices.filter(OpenWakeWordRouteDevice::isBluetoothSco)
        }
        if (matching.size != 1) {
            throw OpenWakeWordRouteFailure(
                OpenWakeWordError.ROUTE_UNAVAILABLE,
                "current Bluetooth SCO input is missing or ambiguous",
            )
        }
        val candidate = matching.single()
        if (candidate.advertisedSampleRates.isNotEmpty() &&
            !candidate.advertisedSampleRates.contains(request.sampleRate)
        ) {
            throw OpenWakeWordRouteFailure(
                OpenWakeWordError.ROUTE_UNAVAILABLE,
                "Bluetooth SCO input does not advertise 16 kHz",
            )
        }
        return OpenWakeWordSelectedRoute(
            BLUETOOTH_SCO_ROUTE_KIND,
            candidate,
            request.sampleRate,
        )
    }
}

/** Package-visible conversion seam for native-facing unit/instrumentation tests. */
internal object OpenWakeWordPcm16 {
    fun convert(value: Float): Short {
        val finite = if (value.isFinite()) value else 0f
        val clamped = finite.coerceIn(-1f, 1f)
        return round(clamped * 32768f).toInt().coerceIn(-32768, 32767).toShort()
    }
}

/** The pinned openWakeWord embedding model's allocated output is [1, 1, 1, 96]. */
internal object OpenWakeWordEmbeddingContract {
    private val outputShape = intArrayOf(1, 1, 1, 96)
    const val OUTPUT_ELEMENTS = 96

    fun acceptsOutputShape(shape: IntArray): Boolean = shape.contentEquals(outputShape)

    /** Throws [IllegalArgumentException] unless [values] is a finite 96-value embedding. */
    fun requireFinite(values: FloatArray) {
        require(values.size == OUTPUT_ELEMENTS) { "embedding output must contain 96 values" }
        require(values.all(Float::isFinite)) { "embedding output must contain only finite values" }
    }

    fun flattenFinite(values: FloatArray): FloatArray {
        requireFinite(values)
        return values.copyOf()
    }
}

/** Reusable direct buffers for the mel model's two required input shapes. */
internal data class OpenWakeWordMelBuffers(
    val inputSamples: Int,
    val outputRows: Int,
    val input: ByteBuffer = ByteBuffer.allocateDirect(inputSamples * 4)
        .order(ByteOrder.nativeOrder()),
    val output: ByteBuffer = ByteBuffer.allocateDirect(outputRows * 32 * 4)
        .order(ByteOrder.nativeOrder()),
    val floatInput: FloatArray = FloatArray(inputSamples),
    val inputFloats: FloatBuffer = input.asFloatBuffer(),
    val outputFloats: FloatBuffer = output.asFloatBuffer(),
)

internal class OpenWakeWordMelBufferCache {
    private val buffers = mutableMapOf<Int, OpenWakeWordMelBuffers>()

    fun forShape(inputSamples: Int, outputRows: Int): OpenWakeWordMelBuffers =
        buffers.getOrPut(inputSamples) {
            OpenWakeWordMelBuffers(inputSamples, outputRows)
        }.also {
            check(it.outputRows == outputRows) { "mel output shape changed" }
        }

    fun clear() = buffers.clear()
}

internal class OpenWakeWordMelInputShapeCache {
    private var activeSamples: Int? = null

    fun needsResize(inputSamples: Int): Boolean = activeSamples != inputSamples

    fun markResized(inputSamples: Int) {
        activeSamples = inputSamples
    }

    fun clear() {
        activeSamples = null
    }
}

/**
 * Flutter platform callbacks must be delivered on the Android main looper.
 * The detector itself remains serialized on its private worker; this seam
 * keeps those two thread-affinity requirements explicit and testable.
 */
internal class OpenWakeWordPlatformDispatcher(
    private val isMainThread: () -> Boolean,
    private val postToMain: (() -> Unit) -> Unit,
    private val monotonicUs: () -> Long = {
        android.os.SystemClock.elapsedRealtimeNanos() / 1_000L
    },
) {
    fun dispatch(callback: () -> Unit) {
        if (isMainThread()) callback() else postToMain(callback)
    }

    fun resultSuccess(result: MethodChannel.Result, value: Any?) {
        dispatch { result.success(value) }
    }

    fun resultError(
        result: MethodChannel.Result,
        code: String,
        message: String,
        details: Any? = null,
    ) {
        dispatch { result.error(code, message, details) }
    }

    fun resultNotImplemented(result: MethodChannel.Result) {
        dispatch { result.notImplemented() }
    }

    fun eventSuccess(
        sink: EventChannel.EventSink,
        event: Any?,
        shouldDeliver: () -> Boolean = { true },
    ) {
        dispatch {
            if (shouldDeliver()) sink.success(withDispatchTelemetry(event))
        }
    }

    fun eventError(
        sink: EventChannel.EventSink,
        code: String,
        message: String,
        details: Any? = null,
        shouldDeliver: () -> Boolean = { true },
    ) {
        dispatch { if (shouldDeliver()) sink.error(code, message, details) }
    }

    private fun withDispatchTelemetry(event: Any?): Any? {
        val values = event as? Map<*, *> ?: return event
        val nativeScoreUs = (values["nativeScoreUs"] as? Number)?.toLong()
            ?: return event
        val enriched = values.toMutableMap()
        enriched["mainDispatchDelayMs"] =
            (monotonicUs() - nativeScoreUs).coerceAtLeast(0L) / 1000.0
        return enriched
    }

}

internal class OpenWakeWordEventSinkRegistration(val sink: EventChannel.EventSink) {
    val active = AtomicBoolean(true)
}

/** Production sink replacement/cancellation gate used by the channel runtime. */
internal class OpenWakeWordEventSinkRouter(
    private val platform: OpenWakeWordPlatformDispatcher,
) {
    private val active = AtomicReference<OpenWakeWordEventSinkRegistration?>(null)

    fun replace(sink: EventChannel.EventSink?): OpenWakeWordEventSinkRegistration? {
        val registration = sink?.let(::OpenWakeWordEventSinkRegistration)
        active.getAndSet(registration)?.active?.set(false)
        return registration
    }

    fun isActive(registration: OpenWakeWordEventSinkRegistration): Boolean =
        active.get() === registration && registration.active.get()

    fun success(
        registration: OpenWakeWordEventSinkRegistration,
        event: Any?,
        shouldDeliver: () -> Boolean = { true },
    ): Boolean {
        if (!isActive(registration)) return false
        platform.eventSuccess(registration.sink, event) {
            isActive(registration) && shouldDeliver()
        }
        return true
    }

    fun error(
        registration: OpenWakeWordEventSinkRegistration,
        code: String,
        message: String,
        details: Any?,
        shouldDeliver: () -> Boolean = { true },
    ): Boolean {
        if (!isActive(registration)) return false
        platform.eventError(registration.sink, code, message, details) {
            isActive(registration) && shouldDeliver()
        }
        return true
    }
}

private data class PendingFrame(
    val sequence: Long,
    val captureTimestampUs: Long,
    val admittedNs: Long,
    val dartStartUs: Long,
    val chunkDeliveredUs: Long?,
    val chunkInterArrivalUs: Long?,
    val samples: FloatArray,
    val result: MethodChannel.Result,
    val admission: OpenWakeWordAdmission,
)

internal data class NativeCaptureFrame(
    val generation: Long,
    val captureStartUs: Long,
    /** PCM16 handed over by the capture thread, which allocates a fresh array per frame. */
    val samples: ShortArray,
)

/** Shared capture lifetime barrier; invalidation precedes recorder teardown. */
internal class OpenWakeWordCaptureGeneration {
    private val value = AtomicLong(0L)

    @Synchronized
    fun begin(): Long = value.incrementAndGet()

    @Synchronized
    fun invalidate(): Long = value.incrementAndGet()

    fun current(): Long = value.get()

    fun isActive(generation: Long): Boolean = value.get() == generation

    /**
     * A terminal capture failure is detected by the producer immediately
     * before it invalidates the generation as part of teardown. Permit that
     * one already-queued error to reach the main looper, but never permit an
     * error from an older generation after a later capture has begun.
     */
    fun allowsTerminalDelivery(generation: Long): Boolean {
        val current = value.get()
        return current == generation ||
            (generation != Long.MAX_VALUE && current == generation + 1L)
    }
}

internal enum class OpenWakeWordCaptureSource { FRAME_FED, NATIVE, ROUTE_PROBE }

internal enum class NativeSourceState { ACTIVE, STOPPING, UNAVAILABLE }
internal data class NativeSourceReservation(val token: Long, val acquired: Boolean)

/** Atomic source reservation shared by Dart-fed and native capture paths. */
internal class OpenWakeWordCaptureSourceOwnership {
    private var owner: OpenWakeWordCaptureSource? = null
    private var nextToken = 0L
    private var nativeToken: Long? = null
    private var nativeState: NativeSourceState? = null

    @Synchronized
    fun reserve(source: OpenWakeWordCaptureSource): Boolean {
        require(source != OpenWakeWordCaptureSource.NATIVE) { "native reservations require a token" }
        if (owner == source) return true
        if (owner != null) return false
        owner = source
        return true
    }

    @Synchronized
    fun reserveNative(): NativeSourceReservation? {
        if (owner == OpenWakeWordCaptureSource.NATIVE && nativeState == NativeSourceState.ACTIVE) {
            return NativeSourceReservation(nativeToken!!, false)
        }
        if (owner != null) return null
        owner = OpenWakeWordCaptureSource.NATIVE
        val token = ++nextToken
        nativeToken = token
        nativeState = NativeSourceState.ACTIVE
        return NativeSourceReservation(token, true)
    }

    @Synchronized
    fun markStopping(token: Long): Boolean {
        if (nativeToken != token || nativeState != NativeSourceState.ACTIVE) return false
        nativeState = NativeSourceState.STOPPING
        return true
    }

    @Synchronized
    fun markUnavailable(token: Long) {
        if (nativeToken == token && nativeState == NativeSourceState.STOPPING) {
            nativeState = NativeSourceState.UNAVAILABLE
        }
    }

    @Synchronized
    fun releaseNative(token: Long) {
        if (nativeToken == token && owner == OpenWakeWordCaptureSource.NATIVE) {
            owner = null
            nativeToken = null
            nativeState = null
        }
    }

    @Synchronized
    fun nativeState(): NativeSourceState? = nativeState

    @Synchronized
    fun release(source: OpenWakeWordCaptureSource) {
        require(source != OpenWakeWordCaptureSource.NATIVE) { "native release requires its token" }
        if (owner == source) owner = null
    }

    @Synchronized
    fun current(): OpenWakeWordCaptureSource? = owner
}

/** Shared across replacement channel runtimes and other native capture consumers. */
internal object SharedCaptureSourceOwnership {
    val instance = OpenWakeWordCaptureSourceOwnership()
}

/**
 * Production native-reader failure boundary. A reader callback may arrive
 * after ordinary stop; only the generation that still owns invalidation may
 * publish the terminal EventChannel error.
 */
internal class OpenWakeWordNativeCaptureFailureGate(
    private val invalidate: (Long) -> Boolean,
    private val emit: (Long, String) -> Unit,
) {
    fun onFailure(generation: Long, type: String) {
        if (invalidate(generation)) emit(generation, type)
    }
}

/** Reports release only when the actual recorder reader has exited successfully. */
internal class NativeReaderExitBarrier(private val schedule: (Long, () -> Unit) -> Unit) {
    fun await(reader: java.util.concurrent.CompletableFuture<Unit>?, deadlineMs: Long, done: (Boolean) -> Unit) {
        if (reader == null) { done(true); return }
        val completed = AtomicBoolean(false)
        reader.whenComplete { _, error ->
            if (completed.compareAndSet(false, true)) done(error == null)
        }
        schedule(deadlineMs) {
            if (completed.compareAndSet(false, true)) done(false)
        }
    }
}

internal enum class OpenWakeWordCaptureStartStatus {
    STARTED,
    ALREADY_ACTIVE,
    CANCELLED,
    BLOCKED,
    FAILED,
    STALE,
}

internal data class OpenWakeWordCaptureStartResult<T>(
    val status: OpenWakeWordCaptureStartStatus,
    val generation: Long? = null,
    val candidate: T? = null,
)

/**
 * Owns the native capture activation transaction. The same lock protects the
 * request epoch check, idempotent owner check, generation publication,
 * and candidate ownership. Platform activation runs outside that lock. The hook is a deterministic
 * test seam for a cancellation callback that runs before activation; the
 * production path leaves it as a no-op.
 */
internal class OpenWakeWordCaptureActivation<T>(
    private val generation: OpenWakeWordCaptureGeneration,
    private val stateLock: Any,
    private val lifecycleBlocked: () -> Boolean,
    private val clearSlot: () -> Unit,
    private val stopCapture: (T) -> Unit,
) {
    private var activeCapture: T? = null

    fun start(
        requestedEpoch: Long,
        create: (Long) -> T,
        activate: (T) -> Boolean,
        beforeActivate: () -> Unit = {},
    ): OpenWakeWordCaptureStartResult<T> {
        val captureGeneration: Long
        val candidate: T
        synchronized(stateLock) {
            if (!generation.isActive(requestedEpoch)) {
                return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.CANCELLED)
            }
            if (lifecycleBlocked()) {
                return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.BLOCKED)
            }
            activeCapture?.let {
                return OpenWakeWordCaptureStartResult(
                    OpenWakeWordCaptureStartStatus.ALREADY_ACTIVE, generation.current(),
                )
            }
            captureGeneration = generation.begin()
            candidate = create(captureGeneration)
            activeCapture = candidate
        }
        beforeActivate()
        synchronized(stateLock) {
            if (activeCapture !== candidate || !generation.isActive(captureGeneration) || lifecycleBlocked()) {
                if (activeCapture === candidate) activeCapture = null
                return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.STALE, captureGeneration, candidate)
            }
        }
        // Platform allocation/start may block. Cancellation publishes through
        // the state barrier without waiting for this call to return.
        val started = activate(candidate)
        synchronized(stateLock) {
            if (activeCapture !== candidate || !generation.isActive(captureGeneration) || lifecycleBlocked()) {
                if (activeCapture === candidate) activeCapture = null
                return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.STALE, captureGeneration, candidate)
            }
            if (!started) {
                activeCapture = null
                generation.invalidate()
                clearSlot()
                return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.FAILED, captureGeneration, candidate)
            }
            return OpenWakeWordCaptureStartResult(OpenWakeWordCaptureStartStatus.STARTED, captureGeneration)
        }
    }

    fun invalidate(expectedGeneration: Long? = null): Boolean {
        val capture: T?
        synchronized(stateLock) {
            if (expectedGeneration != null &&
                !generation.isActive(expectedGeneration)
            ) return false
            generation.invalidate()
            clearSlot()
            capture = activeCapture
            activeCapture = null
        }
        capture?.let(stopCapture)
        return true
    }
}

/** Converts a hardware AudioTimestamp to the first frame returned by read(). */
internal object OpenWakeWordAudioTimestampOrigin {
    fun validatedFirstFrameUs(
        timestamp: android.media.AudioTimestamp,
        firstReadFramePosition: Long,
        sampleRate: Int,
        clockOffsetUs: Long,
        nowNanoTime: Long,
        previousFramePosition: Long? = null,
        previousOriginUs: Long? = null,
    ): Long = validatedFirstFrameUs(
        timestamp.framePosition,
        timestamp.nanoTime,
        firstReadFramePosition,
        sampleRate,
        clockOffsetUs,
        nowNanoTime,
        previousFramePosition,
        previousOriginUs,
    )

    fun validatedFirstFrameUs(
        framePosition: Long,
        hardwareNanoTime: Long,
        firstReadFramePosition: Long,
        sampleRate: Int,
        clockOffsetUs: Long,
        nowNanoTime: Long,
        previousFramePosition: Long? = null,
        previousOriginUs: Long? = null,
    ): Long = when (
        val assessment = assessFirstFrame(
            framePosition,
            hardwareNanoTime,
            firstReadFramePosition,
            sampleRate,
            clockOffsetUs,
            nowNanoTime,
            previousFramePosition,
            previousOriginUs,
        )
    ) {
        is TimestampAssessment.Accepted -> assessment.originUs
        is TimestampAssessment.Rejected ->
            if (assessment.check == TimestampCheck.OVERFLOW) {
                throw ArithmeticException("AudioRecord timestamp overflow")
            } else {
                throw IllegalArgumentException("AudioRecord timestamp rejected: ${assessment.check.key}")
            }
    }

    /**
     * The validation of [validatedFirstFrameUs] with its outcome as a value: the first comparison a
     * timestamp fails is named, so a caller can count it instead of catching an exception.
     */
    fun assessFirstFrame(
        framePosition: Long,
        hardwareNanoTime: Long,
        firstReadFramePosition: Long,
        sampleRate: Int,
        clockOffsetUs: Long,
        nowNanoTime: Long,
        previousFramePosition: Long? = null,
        previousOriginUs: Long? = null,
    ): TimestampAssessment {
        require(sampleRate > 0)
        if (framePosition < 0L || hardwareNanoTime < 0L) return TimestampAssessment.Rejected(TimestampCheck.NEGATIVE)
        if (hardwareNanoTime > nowNanoTime) return TimestampAssessment.Rejected(TimestampCheck.HARDWARE_TIME_AFTER_NOW)
        if (framePosition < firstReadFramePosition) return TimestampAssessment.Rejected(TimestampCheck.POSITION_BEHIND_READ)
        if (previousFramePosition != null && framePosition < previousFramePosition) {
            return TimestampAssessment.Rejected(TimestampCheck.POSITION_BEHIND_PREVIOUS)
        }
        val originUs = try {
            val frameDelta = Math.subtractExact(framePosition, firstReadFramePosition)
            val wholeSeconds = frameDelta / sampleRate
            val remainder = frameDelta % sampleRate
            val backlogUs = Math.addExact(
                Math.multiplyExact(wholeSeconds, 1_000_000L),
                remainder * 1_000_000L / sampleRate,
            )
            val hardwareUs = hardwareNanoTime / 1_000L
            Math.addExact(Math.subtractExact(hardwareUs, backlogUs), clockOffsetUs)
        } catch (_: ArithmeticException) {
            return TimestampAssessment.Rejected(TimestampCheck.OVERFLOW)
        }
        if (previousOriginUs != null && originUs <= previousOriginUs) {
            return TimestampAssessment.Rejected(TimestampCheck.ORIGIN_NOT_AFTER_PREVIOUS, originUs)
        }
        val mappedNowUs = try {
            Math.addExact(nowNanoTime / 1_000L, clockOffsetUs)
        } catch (_: ArithmeticException) {
            return TimestampAssessment.Rejected(TimestampCheck.OVERFLOW, originUs)
        }
        if (originUs > mappedNowUs) return TimestampAssessment.Rejected(TimestampCheck.ORIGIN_AFTER_NOW, originUs)
        return TimestampAssessment.Accepted(originUs)
    }
}

/** The comparison a hardware timestamp failed; [key] names it in numeric diagnostics. */
internal enum class TimestampCheck(val key: String) {
    /** A negative frame position or capture time. */
    NEGATIVE("negative"),

    /** The capture time is later than the clock reading taken after the read. */
    HARDWARE_TIME_AFTER_NOW("hw_after_now"),

    /** The hardware position is below the number of frames already read. */
    POSITION_BEHIND_READ("behind_read"),

    /** The hardware position went back against the previous accepted timestamp. */
    POSITION_BEHIND_PREVIOUS("behind_prev"),

    /** The first-frame origin did not advance past the previous accepted one. */
    ORIGIN_NOT_AFTER_PREVIOUS("origin_order"),

    /** The first-frame origin lies after the clock reading taken after the read. */
    ORIGIN_AFTER_NOW("origin_after_now"),

    /** The origin arithmetic overflowed. */
    OVERFLOW("overflow"),

    /** The platform gave no timestamp. */
    UNAVAILABLE("unavailable"),
}

internal sealed class TimestampAssessment {
    data class Accepted(val originUs: Long) : TimestampAssessment()

    /** [originUs] is the origin the timestamp implied, when it got as far as computing one. */
    data class Rejected(val check: TimestampCheck, val originUs: Long? = null) : TimestampAssessment()
}

internal data class OpenWakeWordNativeCaptureLease(
    val token: Long,
    val frame: NativeCaptureFrame,
)

/** Capacity-one native capture handoff; the recorder waits for release. */
internal class OpenWakeWordNativeCaptureSlot {
    private val lock = java.lang.Object()
    private var heldToken: Long? = null
    private var nextToken = 0L
    private var pending: NativeCaptureFrame? = null
    private var waitingEvents = 0L

    fun awaitAvailable(isActive: () -> Boolean): Boolean {
        synchronized(lock) {
            if (heldToken != null && isActive()) waitingEvents++
            while (heldToken != null && isActive()) {
                try {
                    lock.wait()
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return false
                }
            }
            return isActive()
        }
    }

    fun offer(frame: NativeCaptureFrame): Boolean {
        return offerLease(frame) != null
    }

    fun offerLease(frame: NativeCaptureFrame): Long? {
        synchronized(lock) {
            if (heldToken != null || pending != null) return null
            val token = ++nextToken
            heldToken = token
            pending = frame
            return token
        }
    }

    fun take(): OpenWakeWordNativeCaptureLease? = synchronized(lock) {
        val token = heldToken ?: return@synchronized null
        val frame = pending ?: return@synchronized null
        pending = null
        OpenWakeWordNativeCaptureLease(token, frame)
    }

    fun release(token: Long) {
        synchronized(lock) {
            if (heldToken == token) {
                heldToken = null
                lock.notifyAll()
            }
        }
    }

    fun clear() {
        synchronized(lock) {
            pending = null
            heldToken = null
            lock.notifyAll()
        }
    }

    fun depth(): Int = synchronized(lock) { if (heldToken != null) 1 else 0 }

    fun waitingEvents(): Long = synchronized(lock) { waitingEvents }

    fun clearWaitingEvents() = synchronized(lock) { waitingEvents = 0L }
}

internal data class OpenWakeWordWindowOrigin(
    val startUs: Long,
    val endUs: Long,
)

/**
 * Bounded sample-origin metadata for overlapping 1,280-sample windows. Chunks sit
 * in primitive ring arrays, so tracking origins allocates only when the number of
 * pending chunks reaches a new high.
 */
internal class OpenWakeWordWindowOriginBuffer {
    private var counts = IntArray(INITIAL_CHUNKS)
    private var startsUs = LongArray(INITIAL_CHUNKS)
    private var head = 0
    private var chunkCount = 0
    private var sampleCount = 0

    fun append(count: Int, startUs: Long) {
        require(count >= 0)
        if (count == 0) return
        if (chunkCount == counts.size) grow()
        val slot = (head + chunkCount) % counts.size
        counts[slot] = count
        startsUs[slot] = startUs
        chunkCount++
        sampleCount += count
    }

    fun takeWindow(count: Int): OpenWakeWordWindowOrigin {
        require(count > 0 && sampleCount >= count)
        val firstStartUs = startsUs[head]
        var remaining = count
        var endUs = firstStartUs
        while (remaining > 0) {
            val take = minOf(counts[head], remaining)
            remaining -= take
            sampleCount -= take
            endUs = startsUs[head] + samplesToUs(take)
            if (take < counts[head]) {
                counts[head] -= take
                startsUs[head] = endUs
            } else {
                head = (head + 1) % counts.size
                chunkCount--
            }
        }
        return OpenWakeWordWindowOrigin(firstStartUs, endUs)
    }

    fun clear() {
        head = 0
        chunkCount = 0
        sampleCount = 0
    }

    private fun grow() {
        val grownCounts = IntArray(counts.size * 2)
        val grownStarts = LongArray(counts.size * 2)
        for (index in 0 until chunkCount) {
            val slot = (head + index) % counts.size
            grownCounts[index] = counts[slot]
            grownStarts[index] = startsUs[slot]
        }
        counts = grownCounts
        startsUs = grownStarts
        head = 0
    }

    private fun samplesToUs(samples: Int): Long = samples * 1_000_000L / 16_000L

    private companion object {
        const val INITIAL_CHUNKS = 8
    }
}

internal class OpenWakeWordAdmission(val timestampUs: Long?)

internal class OpenWakeWordAdmissionAttempt(
    val admission: OpenWakeWordAdmission?,
    val queueDepth: Int,
    val oldestTimestampUs: Long?,
)

/** Thread-safe bounded ledger for resident Handler/native admissions. */
internal class OpenWakeWordAdmissionLedger(private val capacity: () -> Int) {
    private val admissions = ArrayDeque<OpenWakeWordAdmission>()

    constructor(capacity: Int) : this({ capacity })

    @Synchronized
    fun reserve(timestampUs: Long?): OpenWakeWordAdmissionAttempt {
        val limit = capacity()
        if (limit <= 0 || admissions.size >= limit) {
            return OpenWakeWordAdmissionAttempt(null, admissions.size, admissions.peekFirst()?.timestampUs)
        }
        val admission = OpenWakeWordAdmission(timestampUs)
        admissions.addLast(admission)
        return OpenWakeWordAdmissionAttempt(admission, admissions.size, null)
    }

    @Synchronized
    fun release(admission: OpenWakeWordAdmission) {
        admissions.remove(admission)
    }

    @Synchronized
    fun depth(): Int = admissions.size

    @Synchronized
    fun details(): Map<String, Any?> = mapOf(
        "queueDepth" to admissions.size,
        "oldestTimestampUs" to admissions.peekFirst()?.timestampUs,
    )
}

internal class OpenWakeWordChannelRuntime(
    private val context: Context,
    workerHandler: Handler? = null,
    platformDispatcher: OpenWakeWordPlatformDispatcher? = null,
    private val workerPost: ((Runnable) -> Boolean)? = null,
    initiallyInitialized: Boolean = false,
    nativeCaptureFactoryOverride: OpenWakeWordNativeCaptureFactory? = null,
    routedCaptureFactoryOverride: OpenWakeWordRoutedCaptureFactory? = null,
    inputDevicesProviderOverride: (() -> List<OpenWakeWordRouteDevice>)? = null,
    private val sourceOwnership: OpenWakeWordCaptureSourceOwnership = OpenWakeWordCaptureSourceOwnership(),
    private val captureDeadlinesOverride: CaptureDeadlines? = null,
    /** The production service is the caller while the voice foreground service runs (one shared engine). */
    private val callerProvider: () -> CaptureChannelCaller = {
        if (VoiceForegroundService.isRunning) CaptureChannelCaller.PRODUCTION_SERVICE else CaptureChannelCaller.ACTIVITY
    },
    private val routeWakeGate: () -> CommandRouteWakeGate? = { CommandRouteSessions.wakeGate(context) },
    detectorOverride: OpenWakeWordDetector? = null,
    private val monotonicUs: () -> Long = { android.os.SystemClock.elapsedRealtimeNanos() / 1_000L },
) {
    private val thread =
        if (workerHandler == null && workerPost == null) {
            HandlerThread("openwakeword-eval").also { it.start() }
        } else {
            null
        }
    private val handler by lazy { workerHandler ?: Handler(thread!!.looper) }
    private val platform = platformDispatcher ?: run {
        val mainHandler = Handler(Looper.getMainLooper())
        OpenWakeWordPlatformDispatcher(
            isMainThread = { Looper.myLooper() == Looper.getMainLooper() },
            postToMain = { callback -> mainHandler.post { callback() } },
        )
    }
    private val queue = ArrayDeque<PendingFrame>()
    private val pendingEvents = ArrayDeque<Map<String, Any?>>(30)
    private val latencyMs = ArrayDeque<Double>(100)
    // Admission is reserved at the channel boundary before posting to the
    // HandlerThread. This bounds both the owner FIFO and the one frame being
    // processed; a platform caller cannot enqueue an unbounded run of
    // Handler messages while inference is slow.
    private val admissionCapacity = AtomicInteger(0)
    private val admissions = OpenWakeWordAdmissionLedger { admissionCapacity.get() }
    // The reset boundary is published before its Handler message is posted.
    // Calls arriving after that point cannot reserve a native admission while
    // already-admitted frames drain through the FIFO reset barrier.
    private val resetAdmissionLock = Any()
    private val resetRequested = AtomicBoolean(false)
    private val disposeRequested = AtomicBoolean(false)
    private val disposeWaiters = ConcurrentLinkedQueue<MethodChannel.Result>()
    private val detector: OpenWakeWordDetector = detectorOverride ?: OpenWakeWordLiteRuntime(context)
    private val nativeCaptureFactory: OpenWakeWordNativeCaptureFactory =
        nativeCaptureFactoryOverride ?: { captureContext, clockOffsetUs, awaitSlot, submit, onFailure ->
            RoutedAudioRecord(
                captureContext, clockOffsetUs, awaitSlot, submit, onFailure,
                routeActivationDeadlineMs = (captureDeadlinesOverride ?: CaptureDeadlines.load(captureContext)).routeActivationMs,
            )
        }
    private val routedCaptureFactory: OpenWakeWordRoutedCaptureFactory =
        routedCaptureFactoryOverride ?: { captureContext, clockOffsetUs, route, awaitSlot, submit, onFailure ->
            RoutedAudioRecord(
                captureContext,
                clockOffsetUs,
                awaitSlot,
                submit,
                onFailure,
                route,
                routeActivationDeadlineMs = (captureDeadlinesOverride ?: CaptureDeadlines.load(captureContext)).routeActivationMs,
            )
        }
    private val inputDevicesProvider: (() -> List<OpenWakeWordRouteDevice>) =
        inputDevicesProviderOverride ?: {
            val audioManager = context.getSystemService(Context.AUDIO_SERVICE)
                as? android.media.AudioManager
                ?: throw OpenWakeWordRouteFailure(
                    OpenWakeWordError.ROUTE_UNAVAILABLE,
                    "audio input devices are unavailable",
                )
            audioManager.getDevices(android.media.AudioManager.GET_DEVICES_INPUTS)
                .map { info ->
                    OpenWakeWordRouteDevice(
                        info.id,
                        info.type,
                        try {
                            info.sampleRates
                        } catch (_: Throwable) {
                            intArrayOf()
                        },
                        info,
                    )
                }
        }
    private val sinkRouter = OpenWakeWordEventSinkRouter(platform)
    private var sinkRegistration: OpenWakeWordEventSinkRegistration? = null
    private var initialized = initiallyInitialized
    private var modelConfiguration: Map<*, *>? = null
    private var disposed = false
    private var nextSequence = 0L
    private var nextStep = 0L
    private var processing = false
    private var resetResult: MethodChannel.Result? = null
    private val rejectedFrames = AtomicInteger(0)
    // The platform boundary also enforces the source-mode contract. This
    // prevents a caller that bypasses Dart from feeding frames while the
    // app-owned AudioRecord is being started or is active.
    private var nativeLease: Long? = null
    private var nativeLeaseTeardownMs: Long? = null
    private data class NativeReaderReceipt(
        val capture: OpenWakeWordAudioCaptureHandle,
        val leaseToken: Long,
        val teardownMs: Long,
    )
    @Volatile private var latestNativeReader: NativeReaderReceipt? = null
    private val nativeCaptureGeneration = OpenWakeWordCaptureGeneration()
    private val nativeCaptureStateLock = Any()
    private val nativeSlot = OpenWakeWordNativeCaptureSlot()
    private val nativeCaptureActivation = OpenWakeWordCaptureActivation<OpenWakeWordAudioCaptureHandle>(
        nativeCaptureGeneration,
        nativeCaptureStateLock,
        lifecycleBlocked = {
            resetRequested.get() || disposed || disposeRequested.get()
        },
        clearSlot = { nativeSlot.clear() },
        stopCapture = { it.stop() },
    )
    private var nativePreviousCaptureUs: Long? = null
    private val currentRouteMetadata = AtomicReference<Map<String, Any?>?>(null)
    private val routeProbeStop = AtomicBoolean(false)

    fun setEventSink(value: EventChannel.EventSink?) {
        val registration = sinkRouter.replace(value)
        postToWorker {
            sinkRegistration = registration
            if (registration != null && sinkRouter.isActive(registration)) {
                while (pendingEvents.isNotEmpty()) {
                    val event = pendingEvents.removeFirst()
                    sinkRouter.success(registration, event)
                }
            }
        }
    }

    fun notImplemented(result: MethodChannel.Result) {
        platform.resultNotImplemented(result)
    }

    /** Teardown used when a Flutter engine is replaced; no channel result is available. */
    fun shutdown() {
        disposeRequested.set(true)
        sinkRouter.replace(null)
        invalidateNativeCapture()
        sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
        handler.postAtFrontOfQueue {
            if (disposed) return@postAtFrontOfQueue
            disposed = true
            queue.forEach { frame ->
                emitErrorEvent(frame.sequence, OpenWakeWordError.DISPOSED, "detector disposed")
                resultError(frame.result, OpenWakeWordError.DISPOSED, "detector disposed")
                admissions.release(frame.admission)
            }
            queue.clear()
            nativeSlot.clear()
            pendingEvents.clear()
            detector.close()
            while (disposeWaiters.isNotEmpty()) disposeWaiters.poll()?.let { resultSuccess(it, null) }
            thread?.quitSafely()
        }
    }

    fun initialize(result: MethodChannel.Result, configuration: Any? = null) {
        handler.post {
            if (disposed) returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
            else if (initialized) {
                if (configuration == modelConfiguration) resultSuccess(result, null)
                else returnError(result, OpenWakeWordError.MODEL_LOAD, "model configuration cannot change after initialization")
            }
            else {
                try {
                    val runtimeConfiguration = OpenWakeWordRuntimeConfiguration.parse(configuration)
                    detector.initialize(configuration)
                    admissionCapacity.set(runtimeConfiguration.maxPendingAdmissions)
                    modelConfiguration = configuration as? Map<*, *>
                    initialized = true
                    resultSuccess(result, null)
                } catch (e: OpenWakeWordFailure) {
                    returnError(result, e.code, e.message ?: "model load failed", e.details)
                } catch (_: Throwable) {
                    returnError(result, OpenWakeWordError.MODEL_LOAD, "model load failed")
                }
            }
        }
    }

    fun acceptFrame(arguments: Any?, result: MethodChannel.Result) {
        if (disposeRequested.get()) {
            returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
            return
        }
        if (sourceOwnership.current() == OpenWakeWordCaptureSource.NATIVE) {
            returnError(
                result,
                OpenWakeWordError.CAPTURE,
                "native capture is active; frame-fed mode is unavailable",
            )
            return
        }
        val captureTimestampUs = ((arguments as? Map<*, *>)?.get("captureTimestampUs") as? Number)?.toLong()
        val attempt: OpenWakeWordAdmissionAttempt
        val admission: OpenWakeWordAdmission
        val posted: Boolean
        synchronized(resetAdmissionLock) {
            if (resetRequested.get()) {
                rejectedFrames.incrementAndGet()
                returnError(
                    result,
                    OpenWakeWordError.BACKPRESSURE,
                    "reset barrier is pending",
                    admissions.details(),
                )
                return
            }
            if (!sourceOwnership.reserve(OpenWakeWordCaptureSource.FRAME_FED)) {
                returnError(
                    result,
                    OpenWakeWordError.CAPTURE,
                    "native capture is active; frame-fed mode is unavailable",
                )
                return
            }
            attempt = admissions.reserve(captureTimestampUs)
            val reserved = attempt.admission
            if (reserved == null) {
                rejectedFrames.incrementAndGet()
                returnError(
                    result,
                    OpenWakeWordError.BACKPRESSURE,
                    "openWakeWord admission queue is full",
                    mapOf(
                        "queueDepth" to attempt.queueDepth,
                        "oldestTimestampUs" to attempt.oldestTimestampUs,
                    ),
                )
                return
            }
            admission = reserved
            // Reserve and post are one admission-boundary transaction. A
            // reset cannot publish its boundary until this Handler message is
            // queued, preserving FIFO ordering for already-admitted work.
            posted = handler.post {
                // This admission was accepted before the dispose barrier.
                // Let it reach the FIFO drain instead of silently losing its
                // result and reservation when disposal is requested later.
                if (disposed) {
                    admissions.release(admission)
                    returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
                    return@post
                }
                if (!initialized) {
                    admissions.release(admission)
                    returnError(result, OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
                    return@post
                }
                if (resetResult != null) {
                    admissions.release(admission)
                    returnError(
                        result,
                        OpenWakeWordError.BACKPRESSURE,
                        "reset barrier is pending",
                        admissions.details(),
                    )
                    return@post
                }
                val map = arguments as? Map<*, *>
                val sampleRate = (map?.get("sampleRate") as? Number)?.toInt()
                val channels = (map?.get("channels") as? Number)?.toInt()
                val timestamp = (map?.get("captureTimestampUs") as? Number)?.toLong()
                val dartStartUs = (map?.get("dartStartUs") as? Number)?.toLong()
                val chunkDeliveredUs = (map?.get("chunkDeliveredUs") as? Number)?.toLong()
                val chunkInterArrivalUs = (map?.get("chunkInterArrivalUs") as? Number)?.toLong()
                val samples = toFloatArray(map?.get("samples"))
                if (sampleRate != 16000 || channels != 1 || samples == null || samples.size != 512 || timestamp == null || dartStartUs == null) {
                    admissions.release(admission)
                    returnError(result, OpenWakeWordError.BAD_FRAME, "expected mono 16 kHz frame of 512 samples")
                    return@post
                }
                val sequence = nextSequence++
                queue.addLast(
                    PendingFrame(
                        sequence,
                        timestamp,
                        System.nanoTime(),
                        dartStartUs,
                        chunkDeliveredUs,
                        chunkInterArrivalUs,
                        samples.copyOf(),
                        result,
                        admission,
                    ),
                )
                // The result is intentionally completed after this frame has
                // finished inference. Dart therefore owns no unbounded pre-queue
                // and its admission token covers native processing as well.
                pump()
            }
        }
        if (!posted) {
            admissions.release(admission)
            returnError(result, OpenWakeWordError.DISPOSED, "detector executor is unavailable")
        }
    }

    fun reset(result: MethodChannel.Result) {
        synchronized(resetAdmissionLock) {
            if (disposeRequested.get() || disposed) {
                returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
                return
            }
            if (!resetRequested.compareAndSet(false, true)) {
                returnError(
                    result,
                    OpenWakeWordError.BACKPRESSURE,
                    "reset barrier is pending",
                    admissions.details(),
                )
                return
            }
            // Publish the reset boundary before releasing native ownership so
            // a new native start cannot win the gap between teardown and the
            // Handler reset barrier.
            invalidateNativeCapture()
        }
        val posted = postToWorker {
            if (disposed) {
                resetRequested.set(false)
                returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
                return@postToWorker
            }
            // The result is completed only after all frames admitted before
            // this call drain. New frames are rejected by the Dart stop/reset
            // barrier until the completion reaches the caller.
            resetResult = result
            if (!processing && queue.isEmpty() && nativeSlot.depth() == 0) {
                detector.reset()
                clearMetrics()
                nextStep = 0L
                resetResult = null
                resetRequested.set(false)
                sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
                resultSuccess(result, null)
            } else {
                pump()
            }
        }
        if (!posted) {
            resetRequested.set(false)
            sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
            returnError(result, OpenWakeWordError.DISPOSED, "detector executor is unavailable")
        }
    }

    fun dispose(result: MethodChannel.Result) {
        if (!disposeRequested.compareAndSet(false, true)) {
            if (disposed) {
                resultSuccess(result, null)
            } else {
                // The first dispose owns the prioritized lifecycle barrier;
                // concurrent callers wait for that same barrier rather than
                // completing before native resources have closed.
                disposeWaiters.add(result)
            }
            return
        }
        sinkRouter.replace(null)
        invalidateNativeCapture()
        // This is a FIFO lifecycle barrier. Admissions reserved before the
        // boundary remain valid and complete before native resources close.
        val posted = postToWorker {
            if (disposed) {
                resultSuccess(result, null)
                return@postToWorker
            }
            disposed = true
            sinkRegistration = null
            queue.forEach { frame ->
                emitErrorEvent(frame.sequence, OpenWakeWordError.DISPOSED, "detector disposed")
                resultError(frame.result, OpenWakeWordError.DISPOSED, "detector disposed")
                admissions.release(frame.admission)
            }
            queue.clear()
            nativeSlot.clear()
            pendingEvents.clear()
            detector.close()
            sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
            resultSuccess(result, null)
            while (disposeWaiters.isNotEmpty()) disposeWaiters.poll()?.let { resultSuccess(it, null) }
            postToWorker {
                thread?.quitSafely()
            }
        }
        if (!posted) {
            sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
            returnError(result, OpenWakeWordError.DISPOSED, "detector executor is unavailable")
        }
    }

    fun metrics(result: MethodChannel.Result) {
        handler.post {
            if (disposed) {
                returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
                return@post
            }
            val values = latencyMs.toList().sorted()
            fun percentile(p: Double): Double {
                if (values.isEmpty()) return 0.0
                val index = ((values.size - 1) * p).toInt()
                return values[index]
            }
            resultSuccess(
                result,
                mapOf(
                    "sampleCount" to values.size,
                    "p50InferenceMs" to percentile(0.50),
                    "p95InferenceMs" to percentile(0.95),
                    "p99InferenceMs" to percentile(0.99),
                    "maxInferenceMs" to (values.maxOrNull() ?: 0.0),
                    "queueDepth" to queue.size,
                    "rejectedFrames" to rejectedFrames.get(),
                    "nativeSlotWaitingEvents" to nativeSlot.waitingEvents(),
                ) + (currentRouteMetadata.get() ?: emptyMap()),
            )
        }
    }

    private fun pump() {
        if (processing || disposed) return
        val nativeLease = nativeSlot.take()
        if (nativeLease != null) {
            processing = true
            pumpNative(nativeLease)
            return
        }
        if (queue.isEmpty()) return
        processing = true
        val frame = queue.removeFirst()
        val startedNs = System.nanoTime()
        try {
            val records = detector.accept(
                frame.samples,
                frame.captureTimestampUs,
                frame.sequence,
                nextStep,
                frame.dartStartUs,
            )
            nextStep += records.size
            val elapsedMs = (System.nanoTime() - startedNs) / 1_000_000.0
            val nativeScoreUs = monotonicUs()
            if (records.isNotEmpty()) {
                if (latencyMs.size == 100) latencyMs.removeFirst()
                latencyMs.addLast(elapsedMs)
            }
            records.forEach { record ->
                emit(
                    mapOf(
                        "type" to "score",
                        "sequence" to record.sequence,
                        "step" to record.step,
                        "windowStartUs" to record.windowStartUs,
                        "captureEndUs" to record.captureEndUs,
                        "captureTimestampUs" to frame.captureTimestampUs,
                        "dartStartUs" to frame.dartStartUs,
                        "score" to record.score,
                        "wake" to record.wake,
                        "inferenceMs" to elapsedMs,
                        "admissionToScoreMs" to
                            (System.nanoTime() - frame.admittedNs) / 1_000_000.0,
                        "chunkDeliveredUs" to frame.chunkDeliveredUs,
                        "chunkInterArrivalMs" to frame.chunkInterArrivalUs?.let { it / 1000.0 },
                        "nativeScoreUs" to nativeScoreUs,
                    ),
                )
            }
            resultSuccess(frame.result, mapOf("sequence" to frame.sequence, "queueDepth" to admissions.depth() - 1))
        } catch (e: OpenWakeWordFailure) {
            resultError(frame.result, e.code, e.message, e.details)
            emitError(e.code, e.message ?: "inference failed", e.details)
            failQueued(e)
        } catch (_: Throwable) {
            resultError(frame.result, OpenWakeWordError.INFERENCE, "inference failed")
            emitError(OpenWakeWordError.INFERENCE, "inference failed", null)
            failQueued(OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "inference failed"))
        } finally {
            admissions.release(frame.admission)
            processing = false
            if (queue.isEmpty() && resetResult != null) {
                detector.reset()
                clearMetrics()
                nextStep = 0L
                resetResult?.let { resultSuccess(it, null) }
                resetResult = null
                resetRequested.set(false)
                sourceOwnership.release(OpenWakeWordCaptureSource.FRAME_FED)
            }
            postToWorker { pump() }
        }
    }

    private fun pumpNative(lease: OpenWakeWordNativeCaptureLease) {
        val frame = lease.frame
        val sequence = nextSequence++
        val startedNs = System.nanoTime()
        val chunkInterArrivalMs = nativePreviousCaptureUs?.let {
            (frame.captureStartUs - it) / 1000.0
        }
        nativePreviousCaptureUs = frame.captureStartUs
        try {
            if (!nativeCaptureGeneration.isActive(frame.generation)) return
            val detected = detector.accept(
                frame.samples,
                frame.captureStartUs,
                sequence,
                nextStep,
                frame.captureStartUs,
            )
            nextStep += detected.size
            // What the app is told; a debug capture in progress withholds the wake flags.
            val records = WakeStreamTap.frameScored(
                frame.generation,
                frame.samples.size,
                detector.pendingSamples(),
                detected,
            )
            val elapsedMs = (System.nanoTime() - startedNs) / 1_000_000.0
            val nativeScoreUs = monotonicUs()
            if (records.isNotEmpty()) {
                if (latencyMs.size == 100) latencyMs.removeFirst()
                latencyMs.addLast(elapsedMs)
            }
            records.forEach { record ->
                emitNative(
                    frame.generation,
                    mapOf(
                        "type" to "score",
                        "sequence" to record.sequence,
                        "step" to record.step,
                        "windowStartUs" to record.windowStartUs,
                        "captureEndUs" to record.captureEndUs,
                        "captureTimestampUs" to frame.captureStartUs,
                        "dartStartUs" to frame.captureStartUs,
                        "score" to record.score,
                        "wake" to record.wake,
                        "inferenceMs" to elapsedMs,
                        "admissionToScoreMs" to
                            (System.nanoTime() - startedNs) / 1_000_000.0,
                        "chunkDeliveredUs" to frame.captureStartUs,
                        "chunkInterArrivalMs" to chunkInterArrivalMs,
                        "nativeScoreUs" to nativeScoreUs,
                    ),
                )
            }
        } catch (e: OpenWakeWordFailure) {
            invalidateNativeCapture(frame.generation)
            emitNativeError(frame.generation, e.code, e.message ?: "inference failed", e.details)
            detector.reset()
            nextStep = 0L
        } catch (_: Throwable) {
            invalidateNativeCapture(frame.generation)
            emitNativeError(frame.generation, OpenWakeWordError.INFERENCE, "inference failed", null)
            detector.reset()
            nextStep = 0L
        } finally {
            nativeSlot.release(lease.token)
            processing = false
            if (queue.isEmpty() && resetResult != null && nativeSlot.depth() == 0) {
                detector.reset()
                clearMetrics()
                nextStep = 0L
                resetResult?.let { resultSuccess(it, null) }
                resetResult = null
                resetRequested.set(false)
            }
            postToWorker { pump() }
        }
    }

    private fun failQueued(error: OpenWakeWordFailure) {
        while (queue.isNotEmpty()) {
            val queued = queue.removeFirst()
            resultError(queued.result, error.code, error.message, error.details)
            emitErrorEvent(queued.sequence, error.code, error.message)
            admissions.release(queued.admission)
        }
        detector.reset()
        nextStep = 0L
    }

    private fun emit(event: Map<String, Any?>) {
        val registration = sinkRegistration
        if (registration == null || !sinkRouter.success(registration, event)) {
            if (pendingEvents.size == 30) pendingEvents.removeFirst()
            pendingEvents.addLast(event)
        }
    }

    /** Native capture events are never queued across a capture generation. */
    private fun emitNative(generation: Long, event: Map<String, Any?>) {
        if (!nativeCaptureGeneration.isActive(generation)) return
        val registration = sinkRegistration ?: return
        sinkRouter.success(registration, event) {
            nativeCaptureGeneration.isActive(generation)
        }
    }

    private fun emitError(code: String, message: String, details: Map<String, Any?>?) {
        sinkRegistration?.let { registration ->
            sinkRouter.error(registration, code, message, details)
        }
    }

    private fun emitErrorEvent(sequence: Long, code: String, message: String) {
        emit(mapOf("type" to "error", "sequence" to sequence, "code" to code, "message" to message))
    }

    private fun clearMetrics() {
        latencyMs.clear()
        rejectedFrames.set(0)
        nativeSlot.clearWaitingEvents()
        nativePreviousCaptureUs = null
    }

    private fun returnError(
        result: MethodChannel.Result,
        code: String,
        message: String,
        details: Map<String, Any?>? = null,
    ) = platform.resultError(result, code, message, details)

    private fun resultSuccess(result: MethodChannel.Result, value: Any?) {
        platform.resultSuccess(result, value)
    }

    private fun resultError(
        result: MethodChannel.Result,
        code: String,
        message: String,
        details: Any? = null,
    ) = platform.resultError(result, code, message, details)

    private fun toFloatArray(value: Any?): FloatArray? = when (value) {
        is FloatArray -> value
        is DoubleArray -> FloatArray(value.size) { value[it].toFloat() }
        is List<*> -> FloatArray(value.size) { (value[it] as? Number)?.toFloat() ?: Float.NaN }
        else -> null
    }

    private fun parseInputRoute(arguments: Any?): OpenWakeWordInputRouteRequest? {
        val map = arguments as? Map<*, *> ?: return null
        val value = map["inputRoute"] ?: return null
        val route = value as? Map<*, *> ?: throw OpenWakeWordRouteFailure(
            OpenWakeWordError.ROUTE_UNAVAILABLE,
            "input route metadata is invalid",
        )
        val kind = route["kind"] as? String ?: throw OpenWakeWordRouteFailure(
            OpenWakeWordError.ROUTE_UNAVAILABLE,
            "input route kind is required",
        )
        val sampleRate = routeInteger(route["sampleRate"])
            ?.takeIf { it in 1..Int.MAX_VALUE }
            ?.toInt()
            ?: throw OpenWakeWordRouteFailure(
                OpenWakeWordError.ROUTE_UNAVAILABLE,
                "input route sample rate is invalid",
            )
        val deviceIdValue = route["deviceId"]
        val deviceId = when (deviceIdValue) {
            null -> null
            is Number -> routeInteger(deviceIdValue)
                ?.takeIf { it in 0..Int.MAX_VALUE }
                ?.toInt()
            else -> null
        } ?: if (deviceIdValue == null) null else throw OpenWakeWordRouteFailure(
            OpenWakeWordError.ROUTE_UNAVAILABLE,
            "input route device id is invalid",
        )
        return OpenWakeWordInputRouteRequest(kind, deviceId, sampleRate)
    }

    private fun routeInteger(value: Any?): Long? {
        val number = value as? Number ?: return null
        val doubleValue = number.toDouble()
        if (!doubleValue.isFinite() || doubleValue != number.toLong().toDouble()) return null
        return number.toLong()
    }

    private fun selectCurrentInputRoute(
        request: OpenWakeWordInputRouteRequest,
    ): OpenWakeWordSelectedRoute =
        OpenWakeWordRouteSelector.select(request, inputDevicesProvider())

    fun startCapture(arguments: Any?, result: MethodChannel.Result) {
        val evaluationRoute = (arguments as? Map<*, *>)?.get("inputRoute") != null
        if (evaluationRoute && !CaptureRouteFence.admits(callerProvider(), CaptureRoutePurpose.EVALUATION)) {
            returnError(result, OpenWakeWordError.ROUTE_UNAVAILABLE, "evaluation route is unavailable to the production service")
            return
        }
        // Built-in wake consults the command route: Idle or Released, or verified built-in after the re-arm deadline.
        val wakeGate = if (evaluationRoute) null else routeWakeGate()
        val wakeAdmission = wakeGate?.wakeAdmission()
        if (wakeAdmission == WakeAdmission.DENIED) {
            wakeGate?.wakeStartRefused()
            returnError(result, OpenWakeWordError.WAKE_NOT_ADMITTED, "wake is not admitted until the command route is released")
            return
        }
        // Capture the request epoch before queueing. A stop/reset/dispose
        // that wins while this closure is waiting must persistently cancel it.
        val requestedEpoch = nativeCaptureGeneration.current()
        val deadlines = try {
            captureDeadlinesOverride ?: CaptureDeadlines.load(context)
        } catch (_: Throwable) {
            returnError(result, OpenWakeWordError.CAPTURE, "audio capture configuration is unavailable")
            return
        }
        val reservation = synchronized(resetAdmissionLock) {
            if (resetRequested.get()) null else sourceOwnership.reserveNative()?.also {
                if (it.acquired) {
                    nativeLease = it.token
                    nativeLeaseTeardownMs = deadlines.teardownMs
                }
            }
        }
        if (reservation == null) {
            returnError(result, OpenWakeWordError.CAPTURE, "microphone owner is unavailable")
            return
        }
        val nativeReserved = reservation.acquired
        val leaseToken = reservation.token
        val posted = postToWorker postTask@{
            if (disposed || disposeRequested.get()) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
                return@postTask
            }
            if (!initialized) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(result, OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
                return@postTask
            }
            if (!nativeCaptureGeneration.isActive(requestedEpoch)) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(result, OpenWakeWordError.CAPTURE, "capture start was cancelled")
                return@postTask
            }
            val dartClockUs = (arguments as? Map<*, *>)?.get("dartClockUs") as? Number
            if (dartClockUs == null) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(result, OpenWakeWordError.CAPTURE, "Dart clock origin is required")
                return@postTask
            }
            if ((arguments as? Map<*, *>)?.get("captureMode") != "native") {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(
                    result,
                    OpenWakeWordError.CAPTURE,
                    "native capture requires explicit native capture mode",
                )
                return@postTask
            }
            if (!nativeReserved) {
                if (sourceOwnership.nativeState() == NativeSourceState.ACTIVE) {
                    resultSuccess(result, null)
                } else {
                    returnError(result, OpenWakeWordError.CAPTURE, "microphone owner is unavailable")
                }
                return@postTask
            }
            val selectedRoute = try {
                parseInputRoute(arguments)?.let(::selectCurrentInputRoute)
            } catch (error: OpenWakeWordRouteFailure) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(result, error.code, error.message ?: "input route unavailable")
                return@postTask
            } catch (_: Throwable) {
                if (nativeReserved) releaseNativeReservation(leaseToken)
                returnError(
                    result,
                    OpenWakeWordError.ROUTE_UNAVAILABLE,
                    "current input route could not be validated",
                )
                return@postTask
            }
            var generation = 0L
            val clockOffsetUs = dartClockUs.toLong() - captureClockUs()
            val capture = try {
                if (selectedRoute == null) {
                nativeCaptureFactory(
                    context,
                    clockOffsetUs,
                    { awaitNativeSlot(generation) },
                    { samples, captureStartUs -> submitNativeFrame(generation, samples, captureStartUs) },
                    { type -> handleNativeCaptureFailure(generation, type) },
                )
            } else {
                routedCaptureFactory(
                    context,
                    clockOffsetUs,
                    selectedRoute,
                    { awaitNativeSlot(generation) },
                    { samples, captureStartUs -> submitNativeFrame(generation, samples, captureStartUs) },
                    { type -> handleNativeCaptureFailure(generation, type) },
                )
                }
            } catch (_: Throwable) {
                releaseNativeReservation(leaseToken)
                returnError(result, OpenWakeWordError.CAPTURE, "native capture could not be created")
                return@postTask
            }
            latestNativeReader = NativeReaderReceipt(capture, leaseToken, deadlines.teardownMs)
            capture.readerExitedAndReleased.whenComplete { _, error ->
                if (error == null) releaseNativeReservation(leaseToken)
            }
            val outcome = nativeCaptureActivation.start(
                requestedEpoch,
                create = {
                    generation = it
                    // Before the recorder thread starts, so no frame precedes the tap's state.
                    WakeStreamTap.captureStarted(context, it) { capture.activeRecorder() }
                    capture
                },
                activate = {
                    val started = it.start()
                    if (!started) markNativeLeaseStopping(leaseToken, deadlines.teardownMs)
                    started
                },
            )
            when (outcome.status) {
                OpenWakeWordCaptureStartStatus.STARTED,
                -> {
                    if (selectedRoute != null && capture.inputKindVerification != InputKindVerification.VERIFIED) {
                        invalidateNativeCapture(outcome.generation)
                        returnError(result, OpenWakeWordError.ROUTE_SELECTION, "requested SCO input is not verified")
                        return@postTask
                    }
                    if (wakeAdmission == WakeAdmission.VERIFIED_BUILT_IN_ONLY &&
                        capture.inputKindVerification != InputKindVerification.VERIFIED
                    ) {
                        invalidateNativeCapture(outcome.generation)
                        returnError(result, OpenWakeWordError.ROUTE_SELECTION, "wake input is not verified as built-in")
                        return@postTask
                    }
                    val published = synchronized(nativeCaptureStateLock) {
                        if (outcome.generation == null || !nativeCaptureGeneration.isActive(outcome.generation) ||
                            resetRequested.get() || disposeRequested.get() || disposed
                        ) {
                            false
                        } else {
                            currentRouteMetadata.set(captureRouteMetadata(selectedRoute, capture.inputKindVerification))
                            true
                        }
                    }
                    if (published && wakeGate != null && outcome.generation != null) {
                        val wakeGeneration: Long = outcome.generation
                        wakeGate.wakeReaderStarted(capture.inputKindVerification ?: InputKindVerification.UNVERIFIABLE) {
                            handleNativeCaptureFailure(wakeGeneration, ROUTE_SELECTION_FAILURE_PREFIX + "command route needs the microphone")
                        }
                        capture.readerExitedAndReleased.whenComplete { _, error ->
                            if (error == null) wakeGate.wakeReaderExited()
                        }
                    }
                    if (published && outcome.generation != null) {
                        val startedGeneration = outcome.generation
                        sinkRegistration?.let { registration ->
                            sinkRouter.success(registration, mapOf("event" to "nativeCaptureActive")) {
                                nativeCaptureGeneration.isActive(startedGeneration) &&
                                    !capture.readerExitedAndReleased.isDone
                            }
                        }
                    }
                    if (published) resultSuccess(result, null)
                    else returnError(result, OpenWakeWordError.CAPTURE, "native PCM capture was cancelled")
                }
                OpenWakeWordCaptureStartStatus.ALREADY_ACTIVE -> {
                    resultSuccess(result, null)
                }
                OpenWakeWordCaptureStartStatus.BLOCKED ->
                    run {
                        capture.stop()
                        returnError(
                            result,
                            OpenWakeWordError.BACKPRESSURE,
                            "capture lifecycle barrier is pending",
                        )
                    }
                OpenWakeWordCaptureStartStatus.CANCELLED ->
                    run {
                        capture.stop()
                        returnError(
                            result,
                            OpenWakeWordError.CAPTURE,
                            "capture start was cancelled",
                        )
                    }
                OpenWakeWordCaptureStartStatus.FAILED -> {
                    outcome.candidate?.stop()
                    WakeStreamTap.captureStopped()
                    markNativeLeaseStopping(leaseToken, deadlines.teardownMs)
                    val failure = outcome.candidate?.startFailure
                    returnError(
                        result,
                        failure?.code ?: OpenWakeWordError.CAPTURE,
                        failure?.message ?: "native PCM capture could not start",
                        failure?.details,
                    )
                }
                OpenWakeWordCaptureStartStatus.STALE -> {
                    outcome.candidate?.stop()
                    returnError(
                        result,
                        OpenWakeWordError.CAPTURE,
                        "native PCM capture was cancelled",
                    )
                }
            }
        }
        if (!posted) {
            if (nativeReserved) releaseNativeReservation(leaseToken)
            returnError(result, OpenWakeWordError.DISPOSED, "detector executor is unavailable")
        }
    }

    /** Reserves the platform source before a Dart recorder is opened. */
    fun claimFrameFedCapture(result: MethodChannel.Result) {
        if (disposeRequested.get()) {
            returnError(result, OpenWakeWordError.DISPOSED, "detector disposed")
            return
        }
        synchronized(resetAdmissionLock) {
            if (resetRequested.get()) {
                returnError(result, OpenWakeWordError.BACKPRESSURE, "reset barrier is pending")
                return
            }
            if (!sourceOwnership.reserve(OpenWakeWordCaptureSource.FRAME_FED)) {
                returnError(
                    result,
                    OpenWakeWordError.CAPTURE,
                    "native capture is active; frame-fed mode is unavailable",
                )
                return
            }
        }
        resultSuccess(result, null)
    }

    private fun emitNativeError(
        generation: Long,
        code: String,
        message: String,
        details: Map<String, Any?>?,
    ) {
        if (!nativeCaptureGeneration.allowsTerminalDelivery(generation)) return
        sinkRegistration?.let { registration ->
            sinkRouter.error(registration, code, message, details) {
                nativeCaptureGeneration.allowsTerminalDelivery(generation)
            }
        }
    }

    private fun handleNativeCaptureFailure(generation: Long, type: String) {
        val routeFailure = type.removePrefix(ROUTE_SELECTION_FAILURE_PREFIX)
            .takeIf { it != type }
        OpenWakeWordNativeCaptureFailureGate(
            invalidate = { failedGeneration -> invalidateNativeCapture(failedGeneration) },
            emit = { failedGeneration, failedType ->
                // Teardown/invalidation is the lifecycle boundary. Queue the
                // terminal error only after it closes so immediate main
                // dispatch observes the retired generation safely.
                emitNativeError(
                    failedGeneration,
                    routeFailure?.let { OpenWakeWordError.ROUTE_SELECTION }
                        ?: OpenWakeWordError.CAPTURE,
                    routeFailure ?: "native PCM capture failed",
                    mapOf("type" to failedType),
                )
            },
        ).onFailure(generation, type)
    }

    fun awaitCaptureReaderExit(result: MethodChannel.Result) {
        val reader = latestNativeReader
        if (reader == null) {
            resultSuccess(result, null)
            return
        }
        NativeReaderExitBarrier { delay, callback -> CaptureTeardownScheduler.schedule(delay, callback) }
            .await(reader.capture.readerExitedAndReleased, reader.teardownMs) { exited ->
                if (exited) {
                    // CompletableFuture callbacks need not run in registration order.
                    // Release this exact token before reporting the exit to Dart.
                    releaseNativeReservation(reader.leaseToken)
                    resultSuccess(result, null)
                } else {
                    returnError(result, OpenWakeWordError.CAPTURE, "native recorder release not confirmed")
                }
            }
    }

    fun stopCapture(result: MethodChannel.Result) {
        invalidateNativeCapture()
        resultSuccess(result, null)
    }

    /** Explicit diagnostic entrypoint; never used by the production wake path. */
    fun runRouteProbe(arguments: Any?, result: MethodChannel.Result) {
        if (!CaptureRouteFence.admits(callerProvider(), CaptureRoutePurpose.EVALUATION)) {
            returnError(result, OpenWakeWordError.ROUTE_UNAVAILABLE, "evaluation route is unavailable to the production service")
            return
        }
        if (!sourceOwnership.reserve(OpenWakeWordCaptureSource.ROUTE_PROBE)) {
            returnError(result, OpenWakeWordError.CAPTURE, "another microphone owner is active")
            return
        }
        routeProbeStop.set(false)
        val posted = postToWorker {
            try {
                val config = HeadsetRouteProbeConfig.fromMap(arguments)
                val metadata = HeadsetRouteProbeRunner(
                    HeadsetRouteProbeAndroidPlatform(context),
                    config,
                    routeProbeStop::get,
                ).run()
                check(HeadsetRouteProbeResultContract.isSafe(metadata)) {
                    "route probe produced an unsafe metadata result"
                }
                resultSuccess(result, metadata)
            } catch (error: IllegalArgumentException) {
                returnError(result, OpenWakeWordError.CAPTURE, error.message ?: "invalid probe configuration")
            } catch (error: Throwable) {
                returnError(result, OpenWakeWordError.CAPTURE, error.message ?: "route probe unavailable")
            } finally {
                sourceOwnership.release(OpenWakeWordCaptureSource.ROUTE_PROBE)
            }
        }
        if (!posted) {
            sourceOwnership.release(OpenWakeWordCaptureSource.ROUTE_PROBE)
            returnError(result, OpenWakeWordError.DISPOSED, "detector executor is unavailable")
        }
    }

    fun stopRouteProbe(result: MethodChannel.Result) {
        routeProbeStop.set(true)
        resultSuccess(result, null)
    }

    private fun awaitNativeSlot(generation: Long): Boolean {
        return nativeSlot.awaitAvailable {
            !disposed && !disposeRequested.get() && nativeCaptureGeneration.isActive(generation)
        }
    }

    private fun submitNativeFrame(
        generation: Long,
        samples: ShortArray,
        captureStartUs: Long,
    ): Boolean {
        val leaseToken: Long?
        synchronized(nativeCaptureStateLock) {
            if (disposed || disposeRequested.get() ||
                !nativeCaptureGeneration.isActive(generation)
            ) return false
            leaseToken = nativeSlot.offerLease(
                NativeCaptureFrame(
                    generation,
                    captureStartUs,
                    samples,
                ),
            )
        }
        // Debug builds copy the accepted frame before the evaluator can score it.
        if (leaseToken != null) WakeStreamTap.frame(generation, samples, captureStartUs)
        if (leaseToken != null && !postToWorker { pump() }) {
            nativeSlot.release(leaseToken)
            return false
        }
        return leaseToken != null
    }

    private fun releaseNativeReservation(token: Long) {
        synchronized(resetAdmissionLock) {
            sourceOwnership.releaseNative(token)
            if (nativeLease == token) {
                nativeLease = null
                nativeLeaseTeardownMs = null
            }
        }
    }

    private fun markNativeLeaseStopping(token: Long, deadlineMs: Long) {
        synchronized(resetAdmissionLock) {
            if (nativeLease == token && sourceOwnership.markStopping(token)) {
                CaptureTeardownScheduler.schedule(deadlineMs) { sourceOwnership.markUnavailable(token) }
            }
        }
    }

    private fun invalidateNativeCapture(generation: Long? = null): Boolean {
        return synchronized(resetAdmissionLock) {
            val invalidated = nativeCaptureActivation.invalidate(generation)
            if (invalidated) {
                WakeStreamTap.captureStopped()
                currentRouteMetadata.set(null)
                nativePreviousCaptureUs = null
                val token = nativeLease
                val deadline = nativeLeaseTeardownMs
                if (token != null && deadline != null) markNativeLeaseStopping(token, deadline)
            }
            invalidated
        }
    }

    private fun captureClockUs(): Long = System.nanoTime() / 1_000L

    private fun postToWorker(task: () -> Unit): Boolean =
        workerPost?.invoke(Runnable(task)) ?: handler.post(task)
}

internal data class ScoreRecord(
    val sequence: Long,
    val step: Long,
    val windowStartUs: Long,
    val captureEndUs: Long,
    val score: Float,
    val wake: Boolean,
)

private class OpenWakeWordFailure(
    val code: String,
    override val message: String,
    val details: Map<String, Any?>? = null,
) : Exception(message)

/**
 * What the channel runtime needs from the detector. The LiteRT state machine
 * is the production implementation; a test supplies one that returns scores
 * without loading models, so score delivery runs through the real runtime.
 */
internal interface OpenWakeWordDetector {
    fun initialize(configurationValue: Any? = null)

    /** Samples received but not yet part of a scored 1,280-sample window. */
    fun pendingSamples(): Int

    fun accept(samples: FloatArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long): List<ScoreRecord>

    fun accept(samples: ShortArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long): List<ScoreRecord>

    fun reset()

    fun close()
}

/** Three-interpreter CPU-only LiteRT state machine. */
private class OpenWakeWordLiteRuntime(private val context: Context) : OpenWakeWordDetector {
    // LiteRT 1.4.2's v1 artifact intentionally keeps the compatibility
    // namespace org.tensorflow.lite.Interpreter.
    private var mel: org.tensorflow.lite.Interpreter? = null
    private var embedding: org.tensorflow.lite.Interpreter? = null
    private var classifier: org.tensorflow.lite.Interpreter? = null
    private val audio = OpenWakeWordAudioWindow()
    private val pendingOrigins = OpenWakeWordWindowOriginBuffer()
    private val mels = OpenWakeWordFeatureHistory(
        capacity = OpenWakeWordFrontendGeometry.EMBEDDING_MEL_ROWS,
        featureSize = OpenWakeWordFrontendGeometry.MEL_BINS,
        seed = OpenWakeWordFrontendGeometry.MEL_SEED,
    )
    private val melRow = FloatArray(OpenWakeWordFrontendGeometry.MEL_BINS)
    private val embeddingInput = FloatArray(
        OpenWakeWordFrontendGeometry.EMBEDDING_MEL_ROWS * OpenWakeWordFrontendGeometry.MEL_BINS,
    )
    private val embeddingVector = FloatArray(OpenWakeWordEmbeddingContract.OUTPUT_ELEMENTS)
    private val embeddingBuffers = OpenWakeWordTensorBuffers(
        embeddingInput.size,
        OpenWakeWordEmbeddingContract.OUTPUT_ELEMENTS,
    )
    private var classifierBuffers: OpenWakeWordTensorBuffers? = null
    private val scoreOutput = FloatArray(1)
    private val features = OpenWakeWordFeatureHistory()
    private var classifierGeometry: OpenWakeWordClassifierGeometry? = null
    private var classifierInput = FloatArray(0)
    private val melBuffers = OpenWakeWordMelBufferCache()
    private var activeMelBuffers: OpenWakeWordMelBuffers? = null
    private val melInputShape = OpenWakeWordMelInputShapeCache()
    private var step = 0L
    private var runtimeConfiguration: OpenWakeWordRuntimeConfiguration? = null
    private var nextWakeSample = 0L

    override fun initialize(configurationValue: Any?) {
        try {
            val parsed = OpenWakeWordRuntimeConfiguration.parse(configurationValue)
            runtimeConfiguration = parsed
            mel = interpreter(parsed.personal.melAsset).also(::validateMel)
            embedding = interpreter(parsed.personal.embeddingAsset).also(::validateEmbedding)
            val classifierInterpreter = interpreter(parsed.personal.classifierAsset)
            try {
                val geometry = validateClassifier(classifierInterpreter)
                if (parsed.personal.warmupShortfall(geometry) > 0L) {
                    Log.w(
                        LOG_TAG,
                        "manifest warmupSteps ${parsed.personal.warmupSteps} is below the minimum " +
                            "${OpenWakeWordWarmupPolicy.minimumWarmupSteps(geometry.windowCount)} for " +
                            "${geometry.windowCount} classifier windows; loading anyway, early wakes may use seeded history",
                    )
                }
                classifierGeometry = geometry
                classifierInput = FloatArray(geometry.inputElements)
                classifierBuffers = OpenWakeWordTensorBuffers(geometry.inputElements, 1)
            } catch (e: Throwable) {
                classifierInterpreter.close()
                throw e
            }
            classifier = classifierInterpreter
            reset()
        } catch (e: OpenWakeWordFailure) {
            close()
            throw e
        } catch (e: Throwable) {
            close()
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "openWakeWord artifacts are missing or corrupt")
        }
    }

    private fun interpreter(asset: String): org.tensorflow.lite.Interpreter {
        val data = try {
            context.assets.open("flutter_assets/$asset").use { it.readBytes() }
        } catch (_: IOException) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "openWakeWord artifact is unavailable")
        }
        if (data.isEmpty()) throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "openWakeWord artifact is empty")
        return try {
            val options = org.tensorflow.lite.Interpreter.Options().apply { numThreads = 1 }
            // LiteRT's v1 ByteBuffer constructor requires a direct buffer in
            // native byte order. A heap ByteBuffer.wrap() may fail at runtime
            // even though model bytes are valid.
            val model = ByteBuffer.allocateDirect(data.size).order(ByteOrder.nativeOrder())
            model.put(data)
            model.rewind()
            org.tensorflow.lite.Interpreter(model, options)
        } catch (_: Throwable) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "openWakeWord artifact is incompatible")
        }
    }

    private fun requireFloatTensor(
        interpreter: org.tensorflow.lite.Interpreter,
        model: String,
    ) {
        if (interpreter.getInputTensor(0).dataType() != org.tensorflow.lite.DataType.FLOAT32 ||
            interpreter.getOutputTensor(0).dataType() != org.tensorflow.lite.DataType.FLOAT32
        ) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "$model tensor type is incompatible")
        }
    }

    private fun validateMel(interpreter: org.tensorflow.lite.Interpreter) {
        try {
            requireFloatTensor(interpreter, "mel")
            val input = interpreter.getInputTensor(0).shapeSignature()
            val output = interpreter.getOutputTensor(0).shapeSignature()
            if (!input.contentEquals(intArrayOf(-1, -1)) ||
                !output.contentEquals(intArrayOf(-1, 1, -1, 32))
            ) {
                throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "mel tensor contract is incompatible")
            }
            validateMelResize(interpreter, 1280, 5)
            validateMelResize(interpreter, 1760, 8)
        } catch (e: OpenWakeWordFailure) {
            throw e
        } catch (_: Throwable) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "mel tensor resize contract is incompatible")
        }
    }

    private fun validateMelResize(
        interpreter: org.tensorflow.lite.Interpreter,
        inputSamples: Int,
        expectedRows: Int,
    ) {
        interpreter.resizeInput(0, intArrayOf(1, inputSamples))
        interpreter.allocateTensors()
        val shape = interpreter.getOutputTensor(0).shape()
        if (!shape.contentEquals(intArrayOf(1, 1, expectedRows, 32))) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "mel tensor resize contract is incompatible")
        }
    }

    private fun validateEmbedding(interpreter: org.tensorflow.lite.Interpreter) {
        requireFloatTensor(interpreter, "embedding")
        if (!interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, 76, 32, 1)) ||
            !OpenWakeWordEmbeddingContract.acceptsOutputShape(interpreter.getOutputTensor(0).shape())
        ) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "embedding tensor contract is incompatible")
        }
    }

    private fun validateClassifier(interpreter: org.tensorflow.lite.Interpreter): OpenWakeWordClassifierGeometry {
        requireFloatTensor(interpreter, "classifier")
        val geometry = OpenWakeWordClassifierGeometry.fromInputShape(interpreter.getInputTensor(0).shape())
        if (geometry == null ||
            !interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 1))
        ) {
            throw OpenWakeWordFailure(OpenWakeWordError.MODEL_LOAD, "classifier tensor contract is incompatible")
        }
        return geometry
    }

    override fun pendingSamples(): Int = audio.pendingSamples

    override fun accept(samples: FloatArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long): List<ScoreRecord> {
        audio.append(samples)
        return process(samples.size, sequence, firstStep, dartStartUs)
    }

    override fun accept(samples: ShortArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long): List<ScoreRecord> {
        audio.append(samples)
        return process(samples.size, sequence, firstStep, dartStartUs)
    }

    private fun process(sampleCount: Int, sequence: Long, firstStep: Long, dartStartUs: Long): List<ScoreRecord> {
        pendingOrigins.append(sampleCount, dartStartUs)
        val records = ArrayList<ScoreRecord>()
        while (audio.stepReady) {
            val origin = pendingOrigins.takeWindow(OpenWakeWordFrontendGeometry.STEP_SAMPLES)
            val windowStartUs = origin.startUs
            audio.advance()
            val inputSize = if (step == 0L) {
                OpenWakeWordFrontendGeometry.FIRST_INPUT_SAMPLES
            } else {
                OpenWakeWordFrontendGeometry.STEADY_INPUT_SAMPLES
            }
            if (!audio.hasContext(inputSize)) throw OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "insufficient detector context")
            runMel(inputSize)
            mels.copyLast(OpenWakeWordFrontendGeometry.EMBEDDING_MEL_ROWS, embeddingInput)
            runEmbedding(embeddingInput)
            val geometry = classifierGeometry
                ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
            features.push(embeddingVector)
            features.copyLast(geometry.windowCount, classifierInput)
            val score = runClassifier(classifierInput)
            val sampleEnd = try {
                OpenWakeWordCooldownPolicy.sampleEndForStep(step)
            } catch (_: ArithmeticException) {
                throw OpenWakeWordFailure(
                    OpenWakeWordError.INFERENCE,
                    "openWakeWord sample timeline exhausted",
                )
            }
            val runtime = runtimeConfiguration
                ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
            val personal = runtime.personal
            val wake = step >= personal.warmupSteps &&
                sampleEnd >= nextWakeSample &&
                score >= personal.threshold
            if (wake) {
                nextWakeSample = OpenWakeWordCooldownPolicy.nextWakeSample(
                    sampleEnd,
                    personal.cooldownSamples,
                )
            }
            records.add(
                ScoreRecord(
                    sequence,
                    firstStep + records.size,
                    windowStartUs,
                    origin.endUs,
                    score,
                    wake,
                ),
            )
            step++
        }
        return records
    }

    /** Runs the mel model over the newest [size] samples and pushes its rows into the mel history. */
    private fun runMel(size: Int) {
        val interpreter = mel ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
        if (melInputShape.needsResize(size)) {
            val expectedRows = if (size == OpenWakeWordFrontendGeometry.FIRST_INPUT_SAMPLES) 5 else 8
            interpreter.resizeInput(0, intArrayOf(1, size))
            interpreter.allocateTensors()
            val outputShape = interpreter.getOutputTensor(0).shape()
            if (!outputShape.contentEquals(intArrayOf(1, 1, expectedRows, 32))) {
                throw OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "mel model output tensor is incompatible")
            }
            activeMelBuffers = try {
                melBuffers.forShape(size, expectedRows)
            } catch (_: IllegalStateException) {
                throw OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "mel model output tensor is incompatible")
            }
            melInputShape.markResized(size)
        }
        val buffers = activeMelBuffers
            ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
        audio.copyLastAsFloats(size, buffers.floatInput)
        buffers.inputFloats.clear()
        buffers.inputFloats.put(buffers.floatInput)
        buffers.input.rewind()
        buffers.output.clear()
        interpreter.run(buffers.input, buffers.output)
        buffers.outputFloats.clear()
        repeat(buffers.outputRows) {
            buffers.outputFloats.get(melRow)
            for (bin in melRow.indices) melRow[bin] = melRow[bin] / 10f + 2f
            mels.push(melRow)
        }
    }

    /** Runs the embedding model over [input] and leaves the finite 96-value result in [embeddingVector]. */
    private fun runEmbedding(input: FloatArray) {
        val interpreter = embedding ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
        embeddingBuffers.load(input)
        interpreter.run(embeddingBuffers.input, embeddingBuffers.output)
        embeddingBuffers.readOutput(embeddingVector)
        try {
            OpenWakeWordEmbeddingContract.requireFinite(embeddingVector)
        } catch (_: IllegalArgumentException) {
            throw OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "embedding returned an invalid vector")
        }
    }

    private fun runClassifier(input: FloatArray): Float {
        val interpreter = classifier ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
        val buffers = classifierBuffers
            ?: throw OpenWakeWordFailure(OpenWakeWordError.NOT_INITIALIZED, "detector is not initialized")
        buffers.load(input)
        interpreter.run(buffers.input, buffers.output)
        buffers.readOutput(scoreOutput)
        val score = scoreOutput[0]
        if (!score.isFinite() || score < 0f || score > 1f) throw OpenWakeWordFailure(OpenWakeWordError.INFERENCE, "classifier returned an invalid score")
        return score
    }

    override fun reset() {
        audio.clear()
        mels.clear()
        features.clear()
        pendingOrigins.clear()
        melInputShape.clear()
        step = 0L
        nextWakeSample = 0L
    }

    override fun close() {
        mel?.close()
        embedding?.close()
        classifier?.close()
        melBuffers.clear()
        activeMelBuffers = null
        melInputShape.clear()
        mel = null
        embedding = null
        classifier = null
        classifierGeometry = null
        classifierInput = FloatArray(0)
        classifierBuffers = null
        runtimeConfiguration = null
        reset()
    }
}
