package io.github.tensorlord.rubato

import java.util.concurrent.CompletableFuture
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** Receives one wire message on the platform delivery thread. */
internal fun interface PcmMessageSink {
    fun send(message: Map<String, Any?>)
}

/**
 * Delivery side of the transport. [post] runs its task on the delivery thread with the sink that
 * is attached at that moment, or null when the Dart listener is gone. [epoch] changes whenever a
 * listener attaches or detaches, so a message queued for an earlier listener is never delivered.
 */
internal interface PcmEventPort {
    val epoch: Long

    /** Whether a Dart listener is attached now. */
    val attached: Boolean
    fun post(task: (PcmMessageSink?) -> Unit)
}

internal sealed class PcmOpenReply {
    data class Started(
        val purpose: PcmCapturePurpose,
        val generation: Long,
        val route: String,
        val phoneFallback: Boolean,
        val inputVerified: Boolean,
    ) : PcmOpenReply()

    /** No capture was started; the caller uses the ordinary built-in recorder path for this capture. */
    object BuiltInPath : PcmOpenReply()

    /** Headset command capture is not in use at all (API level, manifest, rollout): nothing was opened. */
    data class NotInUse(val reason: String) : PcmOpenReply()

    /** The capture itself is unavailable (route, permission, owner); the caller must not substitute another recorder. */
    data class Unavailable(val reason: String) : PcmOpenReply()
}

/** What the transport needs from the route session; null when headset command capture is off. */
internal typealias CommandRouteSessionProvider = () -> CommandRouteOpening

internal enum class PcmDiscontinuity(val wire: String) {
    NO_CREDIT("no_credit"),
    ROUTE_CHANGED("route_changed"),
    ROUTE_LOST("route_lost"),
    NATIVE_FAILURE("native_failure"),
    PREEMPTED("preempted"),
}

/**
 * The bounded native-to-Dart PCM transport for command capture (over the route session) and the
 * frame-fed wake provider (over a built-in recorder).
 *
 * A capture accumulates frames into batches of [PcmTransportConfiguration.batchSamples]. A batch
 * reserves its credit and byte charge in the shared [PcmCreditLedger] before its buffer exists and
 * keeps both until Dart acknowledges that every sample was consumed or discarded, or until a
 * fenced or listener-less delivery drains it. A capture that cannot reserve ends in a typed
 * discontinuity: its recorder is stopped, the partial batch is dropped and the Dart side
 * discards the utterance or resets the wake history.
 *
 * Cancellation fences the capture first, then releases the microphone and the route request
 * through the route session. Neither waits for Dart to drain; the batches already posted keep
 * occupying the ledger until they are acknowledged or drained.
 */
internal class CommandPcmTransport(
    private val configuration: PcmTransportConfiguration,
    private val port: PcmEventPort,
    private val scheduler: ScheduledExecutorService,
    private val microphoneReleaseWaitMs: Long,
    private val routeSession: CommandRouteSessionProvider,
    private val builtInRecorderFactory: PhoneFallbackRecorderFactory,
    /** Receives every route effect after the transport handled it (route settlement for the service lease). */
    private val routeEffects: (CommandRouteEffect) -> Unit = {},
    private val ledger: PcmCreditLedger = PcmCreditLedger(configuration.maxOutstandingCredits, configuration.transportBytes),
) : CommandFrameSink {
    private enum class CaptureState { ACTIVE, CLOSING, FENCED }

    private inner class Capture(
        val purpose: PcmCapturePurpose,
        val generation: Long,
        val epoch: Long,
        var route: String,
        var phoneFallback: Boolean,
    ) {
        var state = CaptureState.ACTIVE
        var openReply: ((PcmOpenReply) -> Unit)? = null
        var routeGeneration = NO_ROUTE_GENERATION
        var routeLatched = false
        var inputVerified = true
        var batch: ShortArray? = null
        var batchFill = 0
        var batchStartUs = 0L
        var batchCredit: PcmCreditId? = null
        var recorder: OpenWakeWordAudioCaptureHandle? = null

        /** Read on the delivery thread: a fenced capture's queued batches are drained, not delivered. */
        @Volatile var deliveryFenced = false
    }

    private val lock = Any()
    private var active: Capture? = null
    // The command capture that route effects and frames belong to; written only on the route executor (beforeStart of a
    // command open, openFallbackCapture) and never cleared. A stale capture is harmless: every reader (frames, answerCommand,
    // startNotAcquired, endBuiltInPath, readyCue, commandEnded) checks the capture's own state or openReply, so an effect
    // that reaches an ended capture is a no-op. Keep that check in any new reader.
    private var routeCapture: Capture? = null
    private var nextGeneration = 1L
    private var wakeRecorderRelease: CompletableFuture<Unit>? = null

    // ---- Open ----

    /**
     * [captureGeneration] is the caller's lease generation: a command start is tagged with it, so the
     * route session answers it with exactly one settlement or not-acquired effect.
     */
    fun open(
        purpose: PcmCapturePurpose,
        trigger: CommandStartTrigger,
        captureGeneration: Long = CommandRouteLifecycle.NO_CAPTURE,
        reply: (PcmOpenReply) -> Unit,
    ) {
        when (purpose) {
            PcmCapturePurpose.COMMAND -> openCommand(trigger, captureGeneration, reply)
            PcmCapturePurpose.WAKE -> openWake(reply)
        }
    }

    private fun openCommand(trigger: CommandStartTrigger, captureGeneration: Long, reply: (PcmOpenReply) -> Unit) {
        val session = when (val opening = routeSession()) {
            is CommandRouteOpening.NotOpened -> return reply(PcmOpenReply.NotInUse(opening.reason.name.lowercase()))
            is CommandRouteOpening.Opened -> opening.session
        }
        val once = onceReply(reply)
        val capture = synchronized(lock) {
            if (active != null) null else beginCapture(PcmCapturePurpose.COMMAND, ROUTE_SCO, false).also { it.openReply = once }
        } ?: run {
            // The start never reaches the lifecycle, so its tag is answered here: the caller holds no route.
            if (captureGeneration != CommandRouteLifecycle.NO_CAPTURE) {
                routeEffects(CommandRouteEffect.RouteNotAcquired(captureGeneration))
            }
            return once(PcmOpenReply.Unavailable(REASON_CAPTURE_BUSY))
        }
        // A lifecycle that drops the start (busy span) sends no effect: bound the wait. The cancel below is the lifecycle's
        // whole cancel, not a withdrawal of this start alone: if Dart opened while the lifecycle still served the previous
        // command it would also withdraw that command's pending fallback offer. Dart opens only after its own busy span
        // (the controller prevents it), so this is not reachable today; a tagged withdrawal would need a lifecycle input.
        scheduler.schedule({
            val abandoned = synchronized(lock) { capture.openReply != null && active === capture }
            if (abandoned) {
                fence(capture, takeBatch = true)
                cancelAndReleaseCommand(session, null)
                answer(capture, PcmOpenReply.Unavailable(REASON_NO_RESPONSE))
            }
        }, OPEN_REPLY_TIMEOUT_MS, TimeUnit.MILLISECONDS)
        session.start(trigger, captureGeneration) { synchronized(lock) { routeCapture = capture } }
    }

    private fun openWake(reply: (PcmOpenReply) -> Unit) {
        val once = onceReply(reply)
        val gate: CommandRouteWakeGate? = (routeSession() as? CommandRouteOpening.Opened)?.session
        val admission = gate?.wakeAdmission()
        if (admission == WakeAdmission.DENIED) {
            // Wake is wanted: the next edge that admits it offers the re-arm (as the wake channel's refused start does).
            gate?.wakeStartRefused()
            return once(PcmOpenReply.Unavailable(REASON_ROUTE_NOT_RELEASED))
        }
        val capture = synchronized(lock) {
            if (active != null || wakeRecorderRelease?.isDone == false) {
                null
            } else {
                beginCapture(PcmCapturePurpose.WAKE, ROUTE_BUILT_IN, false).also { it.openReply = once }
            }
        } ?: return once(PcmOpenReply.Unavailable(REASON_CAPTURE_BUSY))
        val registered = AtomicBoolean(false)
        val recorder = builtInRecorderFactory(
            { samples, startUs -> append(capture, WAKE_ROUTE_GENERATION, samples, startUs, false) },
            { failure -> if (failure.isNotEmpty()) discontinuity(capture, PcmDiscontinuity.NATIVE_FAILURE) },
        )
        synchronized(lock) {
            capture.recorder = recorder
            wakeRecorderRelease = recorder.readerExitedAndReleased
        }
        recorder.readerExitedAndReleased.whenComplete { _, error ->
            if (error == null && registered.get()) gate?.wakeReaderExited()
            // The reader ended without a stop from the transport: the stream is discontinuous.
            discontinuity(capture, PcmDiscontinuity.NATIVE_FAILURE)
        }
        Thread({
            val started = recorder.start()
            val verification = recorder.inputKindVerification ?: InputKindVerification.UNVERIFIABLE
            when {
                !started -> {
                    synchronized(lock) { fence(capture, takeBatch = true) }
                    answer(capture, PcmOpenReply.Unavailable(recorder.startFailure?.code ?: REASON_START_FAILED))
                }
                admission == WakeAdmission.VERIFIED_BUILT_IN_ONLY && verification != InputKindVerification.VERIFIED -> {
                    recorder.stop()
                    synchronized(lock) { fence(capture, takeBatch = true) }
                    answer(capture, PcmOpenReply.Unavailable(REASON_INPUT_UNVERIFIED))
                }
                else -> {
                    capture.inputVerified = verification == InputKindVerification.VERIFIED
                    // The route session may ask this reader to stop when a command needs the microphone.
                    if (gate != null) {
                        registered.set(true)
                        gate.wakeReaderStarted(verification) { discontinuity(capture, PcmDiscontinuity.PREEMPTED) }
                    }
                    answer(capture, started(capture))
                }
            }
        }, "pcm-wake-recorder-start").apply { isDaemon = true; start() }
    }

    /**
     * The wake side of the route session, opened at its first use. The wake channel asks for it at every wake start,
     * so another app's SCO hold is seen (and wake paused and re-armed) before any command has run since the process
     * started. Null when headset command capture is off.
     */
    fun wakeGate(): CommandRouteWakeGate? {
        val session = (routeSession() as? CommandRouteOpening.Opened)?.session ?: return null
        session.awaitOpened(ROUTE_OPEN_WAIT_MS)
        return session
    }

    // ---- Frames ----

    /** Route session frames: the command capture only. A frame with no command capture is dropped. */
    override fun accept(generation: Long, samples: ShortArray, captureStartUs: Long, phoneFallback: Boolean): Boolean {
        val capture = synchronized(lock) { routeCapture } ?: return true
        return append(capture, generation, samples, captureStartUs, phoneFallback)
    }

    /** Each recorder submits to the capture it was started for, so a wake frame cannot reach a command. */
    private fun append(
        capture: Capture,
        routeGeneration: Long,
        samples: ShortArray,
        captureStartUs: Long,
        phoneFallback: Boolean,
    ): Boolean {
        var failure: PcmDiscontinuity? = null
        synchronized(lock) {
            if (capture.state != CaptureState.ACTIVE) return true
            if (!capture.routeLatched) {
                capture.routeLatched = true
                capture.routeGeneration = routeGeneration
            } else if (capture.routeGeneration != routeGeneration || capture.phoneFallback != phoneFallback) {
                failure = PcmDiscontinuity.ROUTE_CHANGED
            }
            var offset = 0
            while (failure == null && offset < samples.size) {
                if (capture.batch == null) {
                    // Credit and bytes are reserved before the batch buffer is allocated.
                    val credit = ledger.reserve(capture.purpose, capture.generation, configuration.batchChargeBytes)
                    if (credit == null) {
                        failure = PcmDiscontinuity.NO_CREDIT
                        break
                    }
                    capture.batchCredit = credit
                    capture.batch = ShortArray(configuration.batchSamples)
                    capture.batchFill = 0
                    capture.batchStartUs = captureStartUs + offset * MICROSECONDS_PER_SECOND / PcmTransportConfiguration.SAMPLE_RATE
                }
                val batch = checkNotNull(capture.batch)
                val count = minOf(samples.size - offset, batch.size - capture.batchFill)
                System.arraycopy(samples, offset, batch, capture.batchFill, count)
                capture.batchFill += count
                offset += count
                if (capture.batchFill == batch.size) postBatch(capture)
            }
        }
        failure?.let { discontinuity(capture, it) }
        return true
    }

    /** Called with the lock held, so batches of one capture reach the delivery thread in sequence order. */
    private fun postBatch(capture: Capture) {
        val batch = checkNotNull(capture.batch)
        val credit = checkNotNull(capture.batchCredit)
        val count = capture.batchFill
        val payload = ByteArray(count * 2)
        for (index in 0 until count) {
            payload[index * 2] = batch[index].toByte()
            payload[index * 2 + 1] = (batch[index].toInt() shr 8).toByte()
        }
        val message = mapOf(
            "type" to "batch", "schemaVersion" to SCHEMA_VERSION, "purpose" to credit.purpose.wire,
            "generation" to credit.generation, "sequence" to credit.sequence, "route" to capture.route,
            "phoneFallback" to capture.phoneFallback, "inputVerified" to capture.inputVerified,
            "captureStartUs" to capture.batchStartUs, "samples" to count, "pcm" to payload,
        )
        capture.batch = null
        capture.batchCredit = null
        capture.batchFill = 0
        deliver(capture, message, credit, respectFence = true)
    }

    private fun deliver(capture: Capture, message: Map<String, Any?>, credit: PcmCreditId?, respectFence: Boolean) {
        port.post { sink ->
            val deliverable = sink != null && port.epoch == capture.epoch && !(respectFence && capture.deliveryFenced)
            if (!deliverable) {
                // A fenced or listener-less delivery is a confirmed drain of its own reservation.
                credit?.let(ledger::settle)
                return@post
            }
            try {
                checkNotNull(sink).send(message)
            } catch (error: Throwable) {
                credit?.let(ledger::settle)
                throw error
            }
        }
    }

    // ---- Route effects ----

    /** Effects of the route session, delivered on its executor thread. */
    fun onEffect(effect: CommandRouteEffect) {
        try {
            handle(effect)
        } finally {
            routeEffects(effect)
        }
    }

    private fun handle(effect: CommandRouteEffect) {
        when (effect) {
            is CommandRouteEffect.RouteNotAcquired -> startNotAcquired()
            is CommandRouteEffect.StartCommandRecorder -> answerCommand()
            CommandRouteEffect.UseBuiltInCommandPath -> endBuiltInPath()
            is CommandRouteEffect.ReadyCue -> readyCue()
            is CommandRouteEffect.PhoneFallbackAdmitted -> openFallbackCapture()
            is CommandRouteEffect.CommandEnded -> commandEnded(effect)
            else -> Unit
        }
    }

    private fun answerCommand() {
        val capture = synchronized(lock) { routeCapture } ?: return
        answer(capture, started(capture))
    }

    /** The lifecycle dropped or refused the tagged start: answer the pending open now instead of at the timeout. */
    private fun startNotAcquired() {
        val capture = synchronized(lock) { routeCapture?.takeIf { it.openReply != null } }
            ?: return
        synchronized(lock) { fence(capture, takeBatch = true) }
        answer(capture, PcmOpenReply.Unavailable(REASON_ROUTE_NOT_ACQUIRED))
    }

    private fun endBuiltInPath() {
        val capture = synchronized(lock) { routeCapture?.takeIf { it.openReply != null } }
            ?: return
        synchronized(lock) { fence(capture, takeBatch = true) }
        answer(capture, PcmOpenReply.BuiltInPath)
    }

    private fun openFallbackCapture() {
        val capture = synchronized(lock) {
            if (active != null) null else beginCapture(PcmCapturePurpose.COMMAND, ROUTE_BUILT_IN, true).also { routeCapture = it }
        }
        val session = (routeSession() as? CommandRouteOpening.Opened)?.session
        if (capture == null || !port.attached) {
            // No Dart listener (or an unexpected owner) for the labelled fallback: release the microphone.
            capture?.let { synchronized(lock) { fence(it, takeBatch = true) } }
            session?.cancel()
            return
        }
        deliver(capture, captureEvent("captureOpened", capture) + started(capture).fields(), null, respectFence = false)
    }

    private fun commandEnded(effect: CommandRouteEffect.CommandEnded) {
        val capture = synchronized(lock) { routeCapture } ?: return
        when (effect.outcome) {
            CommandOutcome.CAPTURED -> endCaptured(capture)
            CommandOutcome.DISCARDED -> discontinuity(capture, PcmDiscontinuity.ROUTE_LOST, stopSource = false)
            CommandOutcome.READER_FAILED ->
                discontinuity(
                    capture, PcmDiscontinuity.NATIVE_FAILURE, stopSource = false,
                    detail = effect.detail?.wire,
                    metrics = effect.metrics.takeIf { effect.detail != null },
                )
            CommandOutcome.CANCELLED -> endFenced(capture, "cancelled", effect.reason?.name?.lowercase())
            CommandOutcome.UNAVAILABLE -> endFenced(capture, "unavailable", effect.reason?.name?.lowercase())
        }
    }

    /** The utterance is complete: the partial batch is flushed and delivery continues before the end event. */
    private fun endCaptured(capture: Capture) {
        synchronized(lock) {
            if (capture.state != CaptureState.ACTIVE) return
            capture.state = CaptureState.CLOSING
            if (capture.batch != null && capture.batchFill > 0) postBatch(capture) else dropPartialBatch(capture)
            ledger.retire(capture.purpose, capture.generation)
            if (active === capture) active = null
            deliver(capture, captureEvent("end", capture) + ("reason" to "captured"), null, respectFence = false)
        }
    }

    /** The capture ended without a usable utterance: queued deliveries are drained, not delivered. */
    private fun endFenced(capture: Capture, reason: String, unavailableReason: String?) {
        val first = synchronized(lock) { fence(capture, takeBatch = true) }
        if (!first) return
        val event = captureEvent("end", capture) + ("reason" to reason) +
            (if (unavailableReason != null) mapOf("unavailableReason" to unavailableReason) else emptyMap())
        deliver(capture, event, null, respectFence = false)
        answer(capture, PcmOpenReply.Unavailable(unavailableReason ?: reason))
    }

    // ---- Discontinuity, cancel, disposal ----

    /**
     * [detail] is the closed token of the check that stopped a reader; it is sent only when there is one.
     * [metrics] are that reader's numeric diagnostics ([CaptureDiagnostics.text]), sent with a detail only.
     */
    private fun discontinuity(
        capture: Capture,
        reason: PcmDiscontinuity,
        stopSource: Boolean = true,
        detail: String? = null,
        metrics: String? = null,
    ) {
        val first = synchronized(lock) { fence(capture, takeBatch = true) }
        if (!first) return
        val event = captureEvent("discontinuity", capture) + ("reason" to reason.wire) +
            (if (detail != null) mapOf("detail" to detail) else emptyMap()) +
            (if (detail != null && metrics != null) mapOf("metrics" to metrics) else emptyMap())
        deliver(capture, event, null, respectFence = false)
        answer(capture, PcmOpenReply.Unavailable(reason.wire))
        if (stopSource) stopSource(capture)
    }

    private fun stopSource(capture: Capture) {
        when (capture.purpose) {
            PcmCapturePurpose.COMMAND -> (routeSession() as? CommandRouteOpening.Opened)?.session?.cancel()
            PcmCapturePurpose.WAKE -> capture.recorder?.stop()
        }
    }

    /**
     * Dart ended the capture. The capture is fenced at once; the microphone and the route request
     * are released by the recorder and the route session, whatever Dart has not yet acknowledged.
     * [reply] receives whether the microphone was released within the release wait.
     */
    fun cancel(generation: Long, reply: (Boolean) -> Unit) {
        val once = onceReply(reply)
        val capture = synchronized(lock) { active?.takeIf { it.generation == generation } }
        if (capture == null) return once(true)
        synchronized(lock) { fence(capture, takeBatch = true) }
        when (capture.purpose) {
            PcmCapturePurpose.COMMAND -> {
                val session = (routeSession() as? CommandRouteOpening.Opened)?.session
                if (session == null) once(true) else cancelAndReleaseCommand(session, once)
            }
            PcmCapturePurpose.WAKE -> {
                val recorder = capture.recorder
                if (recorder == null) {
                    once(true)
                } else {
                    recorder.stop()
                    awaitRelease(recorder.readerExitedAndReleased, once)
                }
            }
        }
    }

    private fun cancelAndReleaseCommand(session: CommandRouteSession, reply: ((Boolean) -> Unit)?) {
        val released = session.cancelAndAwaitMicrophoneRelease()
        if (reply != null) awaitRelease(released, reply)
    }

    private fun awaitRelease(released: CompletableFuture<Unit>, reply: (Boolean) -> Unit) {
        val timeout = scheduler.schedule({ reply(false) }, microphoneReleaseWaitMs, TimeUnit.MILLISECONDS)
        released.whenComplete { _, _ ->
            timeout.cancel(false)
            reply(true)
        }
    }

    /** The Dart listener is gone: nothing can acknowledge, so fence the capture and drain the ledger. */
    fun listenerDetached() {
        val capture = synchronized(lock) { active }
        if (capture != null) {
            synchronized(lock) { fence(capture, takeBatch = true) }
            stopSource(capture)
        }
        ledger.settleAll()
    }

    /** An acknowledgement settles only its own reservation; duplicates and unknown ones settle nothing. */
    fun acknowledge(purpose: PcmCapturePurpose, generation: Long, sequence: Long): Boolean =
        ledger.settle(PcmCreditId(purpose, generation, sequence))

    fun occupancy(): PcmCreditOccupancy = ledger.occupancy()

    // ---- Bookkeeping ----

    /** Called with the lock held. */
    private fun beginCapture(purpose: PcmCapturePurpose, route: String, phoneFallback: Boolean): Capture {
        val generation = nextGeneration++
        ledger.begin(purpose, generation)
        return Capture(purpose, generation, port.epoch, route, phoneFallback).also { active = it }
    }

    /**
     * Ends admission and delivery of [capture] once; called with the lock held. Returns whether this
     * call performed the fencing. The partial batch never left native, so its reservation is drained.
     */
    private fun fence(capture: Capture, takeBatch: Boolean): Boolean {
        if (capture.state == CaptureState.FENCED) return false
        capture.state = CaptureState.FENCED
        capture.deliveryFenced = true
        if (takeBatch) dropPartialBatch(capture)
        ledger.retire(capture.purpose, capture.generation)
        if (active === capture) active = null
        return true
    }

    private fun dropPartialBatch(capture: Capture) {
        capture.batchCredit?.let(ledger::settle)
        capture.batch = null
        capture.batchCredit = null
        capture.batchFill = 0
    }

    /**
     * A progress event of a live capture (the ready cue). It respects the delivery fence: a cue queued
     * behind a cancel or a discontinuity is drained, never delivered, so the UI is not told a cancelled
     * or failed capture is ready.
     */
    private fun readyCue() {
        val capture = synchronized(lock) { routeCapture?.takeIf { it.state == CaptureState.ACTIVE } } ?: return
        deliver(capture, captureEvent("ready", capture), null, respectFence = true)
    }

    private fun captureEvent(type: String, capture: Capture): Map<String, Any?> = mapOf(
        "type" to type, "schemaVersion" to SCHEMA_VERSION, "purpose" to capture.purpose.wire,
        "generation" to capture.generation,
    )

    private fun started(capture: Capture) = PcmOpenReply.Started(
        capture.purpose, capture.generation, capture.route, capture.phoneFallback, capture.inputVerified,
    )

    private fun PcmOpenReply.Started.fields(): Map<String, Any?> = mapOf(
        "route" to route, "phoneFallback" to phoneFallback, "inputVerified" to inputVerified,
        "batchSamples" to configuration.batchSamples, "maxOutstandingCredits" to configuration.maxOutstandingCredits,
    )

    /** Answers the pending open of [capture] once. */
    private fun answer(capture: Capture, reply: PcmOpenReply) {
        val pending = synchronized(lock) { capture.openReply.also { capture.openReply = null } }
        pending?.invoke(reply)
    }

    private fun <T> onceReply(reply: (T) -> Unit): (T) -> Unit {
        val answered = AtomicBoolean(false)
        return { value -> if (answered.compareAndSet(false, true)) reply(value) }
    }

    companion object {
        const val SCHEMA_VERSION = 1
        const val ROUTE_SCO = "bluetooth_sco"
        const val ROUTE_BUILT_IN = "built_in"
        const val REASON_CAPTURE_BUSY = "capture_busy"
        const val REASON_NO_RESPONSE = "no_response"
        const val REASON_ROUTE_NOT_ACQUIRED = "route_not_acquired"
        const val REASON_ROUTE_NOT_RELEASED = "route_not_released"
        const val REASON_START_FAILED = "start_failed"
        const val REASON_INPUT_UNVERIFIED = "input_unverified"
        private const val NO_ROUTE_GENERATION = -1L
        private const val WAKE_ROUTE_GENERATION = 0L
        private const val MICROSECONDS_PER_SECOND = 1_000_000L

        /** Upper bound for the wake start's wait for a just-opened route session to read its first snapshot. */
        private const val ROUTE_OPEN_WAIT_MS = 1_000L

        /** Upper bound for a command open whose start the route lifecycle dropped without an effect. */
        private const val OPEN_REPLY_TIMEOUT_MS = 5_000L
    }
}

internal val PcmCapturePurpose.wire: String
    get() = when (this) {
        PcmCapturePurpose.COMMAND -> "command"
        PcmCapturePurpose.WAKE -> "wake"
    }
