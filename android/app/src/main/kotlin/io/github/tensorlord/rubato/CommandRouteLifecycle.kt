package io.github.tensorlord.rubato

import java.util.EnumMap

/** States of the command route lifecycle. */
internal enum class CommandRouteState { IDLE, REQUESTED, CONNECTED, LIVE, STOPPING, CLEARING, UNAVAILABLE, RELEASED }

/** A fresh `getCommunicationDevice()` read; UNKNOWN never counts as either edge. */
internal enum class CommunicationDeviceRead { SCO, NOT_SCO, UNKNOWN }

internal enum class AudioModeRead { NORMAL, NOT_NORMAL, UNKNOWN }

/** EXPLICIT is a tap or Retry the controller accepted; AUTOMATIC and WAKE are not explicit. */
internal enum class CommandStartTrigger { EXPLICIT, AUTOMATIC, WAKE }

internal enum class CommandRouteTimer {
    ACTIVATION, FIRST_LIVE_FRAME, UTTERANCE_CAP, TEARDOWN, RELEASE, QUIET, WAKE_REARM, OTHER_READER_TEARDOWN,
}

/** CAPTURED: the utterance goes on to STT. DISCARDED: the route was lost and the utterance dropped. */
internal enum class CommandOutcome { CAPTURED, DISCARDED, CANCELLED, READER_FAILED, UNAVAILABLE }

internal enum class CommandUnavailableReason {
    PERMISSION, AUDIO_MODE, UNKNOWN_STATE, SILENCED, MICROPHONE_OWNER, IDLE_GATE_SCO, REQUEST_REJECTED,
    ROUTE_NOT_RELEASED, RELEASE_UNCONFIRMED, ACTIVATION_EXPIRED, NO_LIVE_AUDIO, FALLBACK_UNVERIFIED,
}

/** The other microphone owners the lifecycle must see released before it acquires. */
internal enum class OtherMicrophoneReader { WAKE, PHONE_FALLBACK }

internal enum class WakeAdmission { DENIED, ALLOWED, VERIFIED_BUILT_IN_ONLY }

internal sealed class CommandRouteEffect {
    data class StartCommandRecorder(val generation: Long, val pair: CurrentScoPair<*>) : CommandRouteEffect()
    data class StopCommandReader(val generation: Long) : CommandRouteEffect()
    data class ReadyCue(val generation: Long) : CommandRouteEffect()
    /**
     * [detail] names the check that stopped a reader that failed by itself ([CommandOutcome.READER_FAILED]);
     * [metrics] are the numeric diagnostics ([CaptureDiagnostics]) of that moment.
     */
    data class CommandEnded(
        val outcome: CommandOutcome,
        val reason: CommandUnavailableReason? = null,
        val detail: RecorderStopReason? = null,
        val metrics: String? = null,
    ) : CommandRouteEffect()
    /** A labelled phone-microphone capture; admitted only once its recorder is verified built-in. */
    data class StartPhoneFallback(val generation: Long) : CommandRouteEffect()
    data class PhoneFallbackAdmitted(val generation: Long) : CommandRouteEffect()
    object StopPhoneFallback : CommandRouteEffect()
    object StopWake : CommandRouteEffect()
    /**
     * Another app took ([held]) or released the communication device while this app holds no route. [wakeStopped]
     * says the wake reader was asked to stop for it. The wake never listens on the headset: it pauses
     * while [held] and re-arms once, on the built-in microphone, at the clear edge.
     */
    data class ForeignHolderChanged(val held: Boolean, val wakeStopped: Boolean = false) : CommandRouteEffect()
    data class WakeRearmAllowed(val verifiedBuiltInRequired: Boolean) : CommandRouteEffect()
    /**
     * The route reached Released, or the Clearing expiry ended the wait. [captureGeneration] is the tag of the
     * start that acquired this route ([CommandRouteLifecycle.NO_CAPTURE] when that start carried none).
     */
    data class RouteSettled(val generation: Long, val released: Boolean, val captureGeneration: Long) :
        CommandRouteEffect()
    /** A tagged start ended without ever acquiring the route: its caller holds no route to wait for. */
    data class RouteNotAcquired(val captureGeneration: Long) : CommandRouteEffect()
    /** No unique current SCO pair: the command uses the ordinary built-in path, outside this lifecycle. */
    object UseBuiltInCommandPath : CommandRouteEffect()
}

/** Platform reads and the app's own route calls; every read is fresh. */
internal interface CommandRoutePlatform {
    fun recordPermissionGranted(): Boolean
    fun audioMode(): AudioModeRead
    fun communicationDevice(): CommunicationDeviceRead
    /** Re-enumerates the current devices; null when zero or several candidates exist. */
    fun currentScoPair(): CurrentScoPair<*>?
    fun requestCommunicationDevice(pair: CurrentScoPair<*>): Boolean
    fun clearCommunicationDevice()
}

/** Schedules a timer; on expiry the owner calls [CommandRouteLifecycle.timerFired] with the same token. */
internal fun interface CommandRouteTimers {
    fun schedule(timer: CommandRouteTimer, delayMs: Long, token: Long)
}

internal data class CommandRouteDeadlines(
    val routeActivationMs: Long,
    /** Bounds the first non-zero verified frame after Connected, counted from the request call. */
    val firstLiveFrameMs: Long,
    val commandUtteranceMaxMs: Long,
    val teardownMs: Long,
    val routeReleaseMs: Long,
    val routeQuietIntervalMs: Long,
    val wakeRearmWithoutReleaseMs: Long,
)

/**
 * The command route lifecycle. Callers serialize every call (one
 * event at a time, in arrival order); each call returns the effects the caller
 * must perform. Platform reads and the request and clear calls happen inside
 * the call so that a read is fresh at the moment of the decision.
 *
 * A headset attempt that fails (activation expiry, no live frame, loss) ends
 * its command at once; a labelled phone fallback stays offered until the route
 * is Released (or, after an activation expiry with no edge, the quiet interval
 * elapses) and then starts only when eligible and no queued start is waiting.
 */
internal class CommandRouteLifecycle(
    private val deadlines: CommandRouteDeadlines,
    private val platform: CommandRoutePlatform,
    private val timers: CommandRouteTimers,
) {
    private enum class FallbackOffer { NONE, AFTER_RELEASE, AFTER_RELEASE_OR_QUIET }

    var state = CommandRouteState.IDLE
        private set
    /** Acquisition generation; recorder events of an older generation are void. */
    var generation = 0L
        private set
    var commandReaderReleased = true
        private set
    val otherReaderActive: Boolean get() = otherReader != null

    private val running = EnumMap<CommandRouteTimer, Long>(CommandRouteTimer::class.java)
    private var nextTimerToken = 0L
    private val out = mutableListOf<CommandRouteEffect>()

    // One acquisition.
    private var connectEdge = false
    private var scoReadSinceRequest = false
    private var recorderVerified = false
    private var clearIssued = false
    private var releaseEdge = false
    private var activationExpiredBeforeConnect = false
    private var quietElapsed = false
    private var quietExceptionUsed = false
    private var wakeRearmDeadlinePassed = false
    private var fallbackOffer = FallbackOffer.NONE

    // Capture tags: the caller's own identity of a start, echoed on the effects that settle its route hold.
    private var startCapture = NO_CAPTURE
    private var startAcquired = false
    private var queuedCapture = NO_CAPTURE
    private var acquisitionCapture = NO_CAPTURE

    // Controller and microphone ownership.
    private var busy = false
    private var queuedStart = false
    private var pendingStart: CommandStartTrigger? = null
    private var otherReader: OtherMicrophoneReader? = null
    private var otherReaderStopping = false
    private var otherReaderTeardownExpired = false
    private var fallbackAwaitingVerification = false
    private var wakeVerifiedOnly = false
    private var wakeEnabled = false

    // Another app holds the communication device (SCO) while this app holds no route; wake stays paused.
    private var foreignHolder = false
    // The clear edge of a foreign holder re-arms wake only on a recorder verified as built-in.
    private var foreignRearmVerifiedOnly = false

    // Suspensions; only the events named on each clear them.
    private var communicationSuspended = false
    private var silencedSuspended = false

    /** Called once, after the session registered its listeners. */
    fun initialSnapshot(): List<CommandRouteEffect> = emit {
        if (platform.audioMode() != AudioModeRead.NORMAL) communicationSuspended = true
        else if (platform.communicationDevice() == CommunicationDeviceRead.SCO) foreignHolderEdge(CommunicationDeviceRead.SCO)
    }

    fun setWakeEnabled(enabled: Boolean): List<CommandRouteEffect> = emit {
        wakeEnabled = enabled
        if (!enabled && otherReader == OtherMicrophoneReader.WAKE) stopOtherReader()
        if (enabled) offerWake()
    }

    /** The current wake admission, for a wake recorder about to start. */
    fun wakeAdmission(): WakeAdmission = when {
        communicationSuspended || silencedSuspended || foreignHolder -> WakeAdmission.DENIED
        otherReader == OtherMicrophoneReader.PHONE_FALLBACK || otherReaderTeardownExpired -> WakeAdmission.DENIED
        !commandReaderReleased -> WakeAdmission.DENIED
        state == CommandRouteState.IDLE || state == CommandRouteState.RELEASED ->
            if (foreignRearmVerifiedOnly) WakeAdmission.VERIFIED_BUILT_IN_ONLY else WakeAdmission.ALLOWED
        state == CommandRouteState.UNAVAILABLE && wakeRearmDeadlinePassed -> WakeAdmission.VERIFIED_BUILT_IN_ONLY
        else -> WakeAdmission.DENIED
    }

    /**
     * Dart asked for a wake start and the gate refused it. Wake is wanted even when the last busy span ended
     * without wake intent (an activity-only tap after Stop, a tap with wake off), so the next edge that admits
     * wake (Released, the foreign holder's clear edge, the re-arm deadline, mode recovery) offers the re-arm.
     */
    fun wakeStartRefused(): List<CommandRouteEffect> = emit {
        wakeEnabled = true
        offerWake()
    }

    fun wakeReaderStarted(): List<CommandRouteEffect> = emit {
        wakeVerifiedOnly = wakeAdmission() == WakeAdmission.VERIFIED_BUILT_IN_ONLY
        otherReader = OtherMicrophoneReader.WAKE
        otherReaderStopping = false
        wakeEnabled = true
    }

    fun wakeVerified(verification: InputKindVerification): List<CommandRouteEffect> = emit {
        if (otherReader != OtherMicrophoneReader.WAKE || otherReaderStopping) return@emit
        val refused = verification == InputKindVerification.MISMATCH ||
            (wakeVerifiedOnly && verification != InputKindVerification.VERIFIED)
        if (refused) stopOtherReader()
        else if (verification == InputKindVerification.VERIFIED) foreignRearmVerifiedOnly = false
    }

    fun wakeDetected(): List<CommandRouteEffect> = emit {
        if (busy || otherReader != OtherMicrophoneReader.WAKE || otherReaderStopping) return@emit
        when (state) {
            CommandRouteState.IDLE, CommandRouteState.RELEASED -> {
                adoptStart(NO_CAPTURE)
                beginStart(CommandStartTrigger.WAKE)
            }
            CommandRouteState.UNAVAILABLE -> if (wakeVerifiedOnly) {
                busy = true
                adoptStart(NO_CAPTURE)
                end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.ROUTE_NOT_RELEASED)
            }
            else -> Unit
        }
    }

    /**
     * [captureGeneration] tags this start. A start that never acquires the route ends in exactly one
     * [CommandRouteEffect.RouteNotAcquired] (no pair, refused gate, dropped, lapsed while queued). One that acquires it
     * ends in a [CommandRouteEffect.RouteSettled] and may see a second one for the same tag: a settlement with
     * `released = false` (the Clearing expiry, or the release deadline after the quiet-interval exception) is followed by
     * `released = true` when the release edge still arrives (Unavailable exits on it). The first settlement decides the
     * caller's wait; the late one only corrects what the caller reports.
     */
    fun start(trigger: CommandStartTrigger, captureGeneration: Long = NO_CAPTURE): List<CommandRouteEffect> = emit {
        // The controller's busy span (capture start to the end of execution and feedback) drops starts.
        if (busy) return@emit dropTagged(captureGeneration)
        when (state) {
            CommandRouteState.IDLE, CommandRouteState.RELEASED -> {
                adoptStart(captureGeneration)
                beginStart(trigger)
            }
            CommandRouteState.REQUESTED, CommandRouteState.CONNECTED, CommandRouteState.LIVE ->
                dropTagged(captureGeneration)
            CommandRouteState.STOPPING, CommandRouteState.CLEARING ->
                if (trigger == CommandStartTrigger.EXPLICIT) {
                    dropTagged(queuedCapture)
                    queuedStart = true
                    queuedCapture = captureGeneration
                } else {
                    busy = true
                    adoptStart(captureGeneration)
                    end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.ROUTE_NOT_RELEASED)
                }
            CommandRouteState.UNAVAILABLE ->
                if (trigger == CommandStartTrigger.EXPLICIT) {
                    adoptStart(captureGeneration)
                    beginStart(trigger)
                } else {
                    busy = true
                    adoptStart(captureGeneration)
                    end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.ROUTE_NOT_RELEASED)
                }
        }
    }

    /** End of the controller's busy span: capture start through execution and feedback. */
    fun commandFinished(): List<CommandRouteEffect> = emit {
        busy = false
        when {
            fallbackOffer != FallbackOffer.NONE && state == CommandRouteState.RELEASED -> offerFallback()
            state == CommandRouteState.CLEARING && quietElapsed && commandReaderReleased -> applyQuietException()
        }
        offerWake()
    }

    fun communicationDeviceChanged(): List<CommandRouteEffect> = emit {
        val read = platform.communicationDevice()
        // A callback restarts the quiet interval.
        if (running.containsKey(CommandRouteTimer.QUIET)) startTimer(CommandRouteTimer.QUIET, deadlines.routeQuietIntervalMs)
        val holdsHistory = state != CommandRouteState.IDLE && state != CommandRouteState.RELEASED
        if (read == CommunicationDeviceRead.SCO && holdsHistory) scoReadSinceRequest = true
        when (state) {
            CommandRouteState.IDLE, CommandRouteState.RELEASED -> foreignHolderEdge(read)
            CommandRouteState.REQUESTED ->
                if (read == CommunicationDeviceRead.SCO) {
                    connectEdge = true
                    if (recorderVerified) enterConnected()
                } else if (read == CommunicationDeviceRead.NOT_SCO && connectEdge) {
                    loss()
                }
            CommandRouteState.CONNECTED, CommandRouteState.LIVE ->
                if (read == CommunicationDeviceRead.NOT_SCO) loss()
            CommandRouteState.STOPPING -> Unit
            CommandRouteState.CLEARING, CommandRouteState.UNAVAILABLE ->
                if (read == CommunicationDeviceRead.NOT_SCO && clearIssued && scoReadSinceRequest) {
                    releaseEdge = true
                    enterReleased()
                }
        }
    }

    /**
     * With no route of this app's own, a communication device that reads SCO is another app's (the Idle gate rule):
     * wake pauses, its reader stops, and the clear edge re-arms it once. A call or any non-normal mode is the
     * suspension's, not this one's. An UNKNOWN read is no edge.
     */
    private fun foreignHolderEdge(read: CommunicationDeviceRead) {
        if (communicationSuspended) return
        if (read == CommunicationDeviceRead.SCO && !foreignHolder) {
            foreignHolder = true
            val stopsWake = otherReader == OtherMicrophoneReader.WAKE
            out += CommandRouteEffect.ForeignHolderChanged(held = true, wakeStopped = stopsWake)
            if (stopsWake) stopOtherReader()
        } else if (read == CommunicationDeviceRead.NOT_SCO && foreignHolder) {
            foreignHolder = false
            foreignRearmVerifiedOnly = true
            out += CommandRouteEffect.ForeignHolderChanged(held = false)
            offerWake()
        }
    }

    fun audioModeChanged(): List<CommandRouteEffect> = emit {
        val mode = platform.audioMode()
        if (mode != AudioModeRead.NORMAL) {
            communicationSuspended = true
            fallbackOffer = FallbackOffer.NONE
            when (state) {
                CommandRouteState.REQUESTED, CommandRouteState.CONNECTED, CommandRouteState.LIVE -> {
                    end(CommandOutcome.CANCELLED, CommandUnavailableReason.AUDIO_MODE)
                    enterStopping()
                }
                else -> Unit
            }
            if (otherReader == OtherMicrophoneReader.PHONE_FALLBACK) {
                end(CommandOutcome.CANCELLED, CommandUnavailableReason.AUDIO_MODE)
            }
            stopOtherReader()
            return@emit
        }
        if (!communicationSuspended) return@emit
        // Only a fresh normal-mode read recovers; route callbacks never clear suspension.
        communicationSuspended = false
        // A holder that came or went while the mode was not normal was ignored; read it again.
        if (state == CommandRouteState.IDLE || state == CommandRouteState.RELEASED) {
            foreignHolderEdge(platform.communicationDevice())
        }
        if (out.none { it is CommandRouteEffect.WakeRearmAllowed }) offerWake()
    }

    /** The recorder reported silencing without a mode change: only an explicit start clears it. */
    fun captureSilenced(): List<CommandRouteEffect> = emit { silencedSuspended = true }

    fun recorderVerified(recorderGeneration: Long, verification: InputKindVerification): List<CommandRouteEffect> =
        emit {
            if (recorderGeneration != generation || state != CommandRouteState.REQUESTED) return@emit
            when (verification) {
                InputKindVerification.VERIFIED -> {
                    recorderVerified = true
                    if (connectEdge) enterConnected()
                }
                InputKindVerification.MISMATCH -> {
                    end(CommandOutcome.READER_FAILED)
                    enterStopping()
                }
                // A null route or recording configuration never counts as success.
                InputKindVerification.UNVERIFIABLE -> Unit
            }
        }

    /**
     * The first verified frame after Connected that holds a non-zero sample: data flows, so the cue is
     * given. The check is of content presence only, never of loudness.
     */
    fun liveFrame(recorderGeneration: Long): List<CommandRouteEffect> = emit {
        if (recorderGeneration != generation || state != CommandRouteState.CONNECTED) return@emit
        cancelTimer(CommandRouteTimer.FIRST_LIVE_FRAME)
        state = CommandRouteState.LIVE
        out += CommandRouteEffect.ReadyCue(generation)
    }

    fun captureEnded(recorderGeneration: Long): List<CommandRouteEffect> = emit {
        if (recorderGeneration != generation) return@emit
        captureEnd()
    }

    fun commandReaderExited(
        recorderGeneration: Long,
        stopReason: RecorderStopReason? = null,
        stopMetrics: String? = null,
    ): List<CommandRouteEffect> = emit {
        if (recorderGeneration != generation || commandReaderReleased) return@emit
        commandReaderReleased = true
        cancelTimer(CommandRouteTimer.TEARDOWN)
        when (state) {
            CommandRouteState.REQUESTED, CommandRouteState.CONNECTED, CommandRouteState.LIVE -> {
                end(CommandOutcome.READER_FAILED, detail = stopReason, metrics = stopMetrics)
                enterStopping()
            }
            CommandRouteState.STOPPING -> issueClear()
            CommandRouteState.CLEARING ->
                if (releaseEdge) enterReleased() else if (quietElapsed) applyQuietException()
            CommandRouteState.UNAVAILABLE ->
                if (releaseEdge) enterReleased() else offerWake()
            CommandRouteState.RELEASED -> {
                cancelTimer(CommandRouteTimer.RELEASE)
                afterReleased()
            }
            CommandRouteState.IDLE -> Unit
        }
    }

    fun otherReaderExited(reader: OtherMicrophoneReader): List<CommandRouteEffect> = emit {
        if (otherReader != reader) return@emit
        val unverifiedFallback = reader == OtherMicrophoneReader.PHONE_FALLBACK && fallbackAwaitingVerification
        otherReader = null
        otherReaderStopping = false
        otherReaderTeardownExpired = false
        fallbackAwaitingVerification = false
        wakeVerifiedOnly = false
        cancelTimer(CommandRouteTimer.OTHER_READER_TEARDOWN)
        if (unverifiedFallback) end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.FALLBACK_UNVERIFIED)
        val pending = pendingStart
        if (pending != null) {
            pendingStart = null
            gate(pending)
        } else {
            offerWake()
        }
    }

    fun fallbackVerified(verification: InputKindVerification): List<CommandRouteEffect> = emit {
        if (otherReader != OtherMicrophoneReader.PHONE_FALLBACK || !fallbackAwaitingVerification) return@emit
        fallbackAwaitingVerification = false
        if (verification == InputKindVerification.VERIFIED) {
            out += CommandRouteEffect.PhoneFallbackAdmitted(generation)
        } else {
            stopOtherReader()
            end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.FALLBACK_UNVERIFIED)
        }
    }

    fun cancel(): List<CommandRouteEffect> = emit { cancelCommand() }

    /** Service stop, notification Stop or logout: no later automatic wake re-arm. */
    fun stop(): List<CommandRouteEffect> = emit {
        wakeEnabled = false
        cancelCommand()
        if (otherReader == OtherMicrophoneReader.WAKE) stopOtherReader()
    }

    fun permissionLost(): List<CommandRouteEffect> = emit {
        discardQueuedStart()
        fallbackOffer = FallbackOffer.NONE
        if (pendingStart != null) {
            pendingStart = null
            end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.PERMISSION)
        }
        when (state) {
            CommandRouteState.REQUESTED, CommandRouteState.CONNECTED, CommandRouteState.LIVE -> {
                end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.PERMISSION)
                enterStopping()
            }
            else -> Unit
        }
        if (otherReader == OtherMicrophoneReader.PHONE_FALLBACK) {
            end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.PERMISSION)
        }
        stopOtherReader()
    }

    fun timerFired(timer: CommandRouteTimer, token: Long): List<CommandRouteEffect> = emit {
        // A timer that fires after its state was left, or was restarted, is void.
        if (running[timer] != token) return@emit
        running.remove(timer)
        when (timer) {
            CommandRouteTimer.ACTIVATION -> if (state == CommandRouteState.REQUESTED) {
                activationExpiredBeforeConnect = !scoReadSinceRequest
                fallbackOffer = if (activationExpiredBeforeConnect) {
                    FallbackOffer.AFTER_RELEASE_OR_QUIET
                } else {
                    FallbackOffer.AFTER_RELEASE
                }
                end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.ACTIVATION_EXPIRED)
                enterStopping()
            }
            CommandRouteTimer.FIRST_LIVE_FRAME -> if (state == CommandRouteState.CONNECTED) {
                fallbackOffer = FallbackOffer.AFTER_RELEASE
                end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.NO_LIVE_AUDIO)
                enterStopping()
            }
            CommandRouteTimer.UTTERANCE_CAP -> captureEnd()
            CommandRouteTimer.TEARDOWN -> if (state == CommandRouteState.STOPPING) issueClear()
            CommandRouteTimer.RELEASE ->
                if (state == CommandRouteState.CLEARING) {
                    enterUnavailable()
                } else if (state == CommandRouteState.UNAVAILABLE && quietExceptionUsed) {
                    // The release deadline still bounds a queued start after the no-edge fallback exception.
                    out += CommandRouteEffect.RouteSettled(generation, released = false, acquisitionCapture)
                    endQueuedStart()
                } else if (state == CommandRouteState.RELEASED && !commandReaderReleased) {
                    fallbackOffer = FallbackOffer.NONE
                    endQueuedStart()
                }
            CommandRouteTimer.QUIET -> if (state == CommandRouteState.CLEARING) {
                quietElapsed = true
                if (commandReaderReleased) applyQuietException()
            }
            CommandRouteTimer.WAKE_REARM -> {
                wakeRearmDeadlinePassed = true
                if (state == CommandRouteState.UNAVAILABLE) offerWake()
            }
            CommandRouteTimer.OTHER_READER_TEARDOWN -> if (otherReader != null) {
                otherReaderTeardownExpired = true
                if (pendingStart != null) {
                    pendingStart = null
                    end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.MICROPHONE_OWNER)
                }
            }
        }
    }

    private fun beginStart(trigger: CommandStartTrigger) {
        busy = true
        if (otherReader != null) {
            if (otherReaderTeardownExpired) {
                end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.MICROPHONE_OWNER)
                return
            }
            pendingStart = trigger
            stopOtherReader()
            return
        }
        gate(trigger)
    }

    /** Idle gate: normal mode, the microphone owner released, a fresh read that is not SCO. */
    private fun gate(trigger: CommandStartTrigger) {
        if (!platform.recordPermissionGranted()) return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.PERMISSION)
        when (platform.audioMode()) {
            AudioModeRead.UNKNOWN -> return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.UNKNOWN_STATE)
            AudioModeRead.NOT_NORMAL -> {
                communicationSuspended = true
                return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.AUDIO_MODE)
            }
            AudioModeRead.NORMAL -> communicationSuspended = false
        }
        if (silencedSuspended) {
            if (trigger != CommandStartTrigger.EXPLICIT) {
                return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.SILENCED)
            }
            silencedSuspended = false
        }
        if (!commandReaderReleased || otherReader != null) {
            return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.MICROPHONE_OWNER)
        }
        val pair = platform.currentScoPair()
        if (pair == null) {
            out += CommandRouteEffect.UseBuiltInCommandPath
            releaseUnheldCapture()
            return
        }
        when (platform.communicationDevice()) {
            CommunicationDeviceRead.UNKNOWN -> return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.UNKNOWN_STATE)
            CommunicationDeviceRead.SCO -> return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.IDLE_GATE_SCO)
            CommunicationDeviceRead.NOT_SCO -> if (foreignHolder) {
                // The holder left before its callback arrived: nothing of it remains to wait for.
                foreignHolder = false
                out += CommandRouteEffect.ForeignHolderChanged(held = false)
            }
        }
        // One attempt per eligibility event; a refused request holds nothing, so nothing is cleared.
        val accepted = try {
            platform.requestCommunicationDevice(pair)
        } catch (_: RuntimeException) {
            false
        }
        if (!accepted) return end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.REQUEST_REJECTED)
        running.clear()
        generation++
        startAcquired = true
        acquisitionCapture = startCapture
        connectEdge = false
        scoReadSinceRequest = false
        recorderVerified = false
        clearIssued = false
        releaseEdge = false
        activationExpiredBeforeConnect = false
        quietElapsed = false
        quietExceptionUsed = false
        wakeRearmDeadlinePassed = false
        fallbackOffer = FallbackOffer.NONE
        commandReaderReleased = false
        state = CommandRouteState.REQUESTED
        startTimer(CommandRouteTimer.ACTIVATION, deadlines.routeActivationMs)
        // Counted from the request call; the ordering keeps it after the activation deadline. It ends the
        // attempt as no live audio when no verified frame with a non-zero sample arrives after Connected.
        startTimer(CommandRouteTimer.FIRST_LIVE_FRAME, deadlines.firstLiveFrameMs)
        out += CommandRouteEffect.StartCommandRecorder(generation, pair)
    }

    private fun enterConnected() {
        cancelTimer(CommandRouteTimer.ACTIVATION)
        state = CommandRouteState.CONNECTED
        startTimer(CommandRouteTimer.UTTERANCE_CAP, deadlines.commandUtteranceMaxMs)
    }

    private fun captureEnd() {
        if (state != CommandRouteState.CONNECTED && state != CommandRouteState.LIVE) return
        end(CommandOutcome.CAPTURED)
        enterStopping()
    }

    /** Loss edge: the utterance is discarded; fallback is offered once the route is Released. */
    private fun loss() {
        fallbackOffer = FallbackOffer.AFTER_RELEASE
        end(CommandOutcome.DISCARDED)
        enterStopping()
    }

    private fun enterStopping() {
        cancelTimer(CommandRouteTimer.ACTIVATION)
        cancelTimer(CommandRouteTimer.FIRST_LIVE_FRAME)
        cancelTimer(CommandRouteTimer.UTTERANCE_CAP)
        state = CommandRouteState.STOPPING
        if (commandReaderReleased) {
            issueClear()
            return
        }
        out += CommandRouteEffect.StopCommandReader(generation)
        startTimer(CommandRouteTimer.TEARDOWN, deadlines.teardownMs)
    }

    /** The clear call: once per acquisition, only for the app's own request, after the reader or its expiry. */
    private fun issueClear() {
        cancelTimer(CommandRouteTimer.TEARDOWN)
        if (platform.communicationDevice() == CommunicationDeviceRead.SCO) scoReadSinceRequest = true
        try {
            platform.clearCommunicationDevice()
        } catch (_: RuntimeException) {
            // The release deadline still decides; an unconfirmed release ends Unavailable.
        }
        clearIssued = true
        state = CommandRouteState.CLEARING
        startTimer(CommandRouteTimer.RELEASE, deadlines.routeReleaseMs)
        startTimer(CommandRouteTimer.WAKE_REARM, deadlines.wakeRearmWithoutReleaseMs)
        if (activationExpiredBeforeConnect) startTimer(CommandRouteTimer.QUIET, deadlines.routeQuietIntervalMs)
    }

    /**
     * The release edge establishes Released; reader ownership remains a separate gate. `RouteSettled(released = true)`
     * therefore says the route (the SCO link) is released, not that the command reader exited: after a teardown expiry
     * the clear was issued with the reader unreleased, and the edge settles at once while [commandReaderReleased] is false
     * (the gate, [wakeAdmission] and the fallback offer still wait for the reader).
     */
    private fun enterReleased() {
        if (commandReaderReleased) cancelTimer(CommandRouteTimer.RELEASE)
        cancelTimer(CommandRouteTimer.QUIET)
        cancelTimer(CommandRouteTimer.WAKE_REARM)
        state = CommandRouteState.RELEASED
        out += CommandRouteEffect.RouteSettled(generation, released = true, acquisitionCapture)
        if (commandReaderReleased) afterReleased()
    }

    private fun afterReleased() {
        if (queuedStart) {
            // The user's explicit start takes the microphone; the fallback offer lapses.
            queuedStart = false
            fallbackOffer = FallbackOffer.NONE
            adoptStart(queuedCapture)
            queuedCapture = NO_CAPTURE
            beginStart(CommandStartTrigger.EXPLICIT)
            return
        }
        if (fallbackOffer != FallbackOffer.NONE) {
            offerFallback()
            if (otherReader != null) return
        }
        offerWake()
    }

    private fun enterUnavailable() {
        cancelTimer(CommandRouteTimer.QUIET)
        state = CommandRouteState.UNAVAILABLE
        fallbackOffer = FallbackOffer.NONE
        out += CommandRouteEffect.RouteSettled(generation, released = false, acquisitionCapture)
        endQueuedStart()
        offerWake()
    }

    /** A queued start that is dropped without ending the command still releases its tag. */
    private fun discardQueuedStart() {
        queuedStart = false
        dropTagged(queuedCapture)
        queuedCapture = NO_CAPTURE
    }

    private fun endQueuedStart() {
        if (!queuedStart) return
        queuedStart = false
        busy = true
        adoptStart(queuedCapture)
        queuedCapture = NO_CAPTURE
        end(CommandOutcome.UNAVAILABLE, CommandUnavailableReason.RELEASE_UNCONFIRMED)
    }

    /** Verified phone fallback after the quiet interval; no release edge came, so the route stays Unavailable. */
    private fun applyQuietException() {
        if (fallbackOffer != FallbackOffer.AFTER_RELEASE_OR_QUIET || scoReadSinceRequest || queuedStart) return
        if (busy || !fallbackEligible()) return
        quietExceptionUsed = true
        state = CommandRouteState.UNAVAILABLE
        startFallback()
    }

    /** A pending offer starts once the controller is free; an ineligible offer lapses. */
    private fun offerFallback() {
        if (busy) return
        if (fallbackEligible()) startFallback() else fallbackOffer = FallbackOffer.NONE
    }

    private fun fallbackEligible(): Boolean =
        commandReaderReleased && otherReader == null && !otherReaderTeardownExpired &&
            !communicationSuspended && !silencedSuspended &&
            platform.recordPermissionGranted() && platform.audioMode() == AudioModeRead.NORMAL

    private fun startFallback() {
        fallbackOffer = FallbackOffer.NONE
        busy = true
        otherReader = OtherMicrophoneReader.PHONE_FALLBACK
        otherReaderStopping = false
        fallbackAwaitingVerification = true
        out += CommandRouteEffect.StartPhoneFallback(generation)
    }

    private fun cancelCommand() {
        discardQueuedStart()
        fallbackOffer = FallbackOffer.NONE
        if (pendingStart != null) {
            pendingStart = null
            end(CommandOutcome.CANCELLED)
        }
        when (state) {
            CommandRouteState.REQUESTED, CommandRouteState.CONNECTED, CommandRouteState.LIVE -> {
                end(CommandOutcome.CANCELLED)
                enterStopping()
            }
            else -> Unit
        }
        if (otherReader == OtherMicrophoneReader.PHONE_FALLBACK) {
            end(CommandOutcome.CANCELLED)
            stopOtherReader()
        }
    }

    private fun stopOtherReader() {
        val reader = otherReader ?: return
        if (otherReaderStopping) return
        otherReaderStopping = true
        out += if (reader == OtherMicrophoneReader.WAKE) CommandRouteEffect.StopWake else CommandRouteEffect.StopPhoneFallback
        startTimer(CommandRouteTimer.OTHER_READER_TEARDOWN, deadlines.teardownMs)
    }

    /** Wake re-arms only from Idle or Released, or verified built-in after the deadline without a release edge. */
    private fun offerWake() {
        if (!wakeEnabled || busy || otherReader != null) return
        val admission = wakeAdmission()
        if (admission == WakeAdmission.DENIED) return
        if (!platform.recordPermissionGranted() || platform.audioMode() != AudioModeRead.NORMAL) return
        out += CommandRouteEffect.WakeRearmAllowed(admission == WakeAdmission.VERIFIED_BUILT_IN_ONLY)
    }

    private fun end(
        outcome: CommandOutcome,
        reason: CommandUnavailableReason? = null,
        detail: RecorderStopReason? = null,
        metrics: String? = null,
    ) {
        out += CommandRouteEffect.CommandEnded(outcome, reason, detail, metrics)
        releaseUnheldCapture()
    }

    /** Makes [captureGeneration] the start being processed; it holds no route until it acquires one. */
    private fun adoptStart(captureGeneration: Long) {
        startCapture = captureGeneration
        startAcquired = false
    }

    /** A start that ended before acquiring the route releases its tag at once; an acquisition settles instead. */
    private fun releaseUnheldCapture() {
        if (startAcquired || startCapture == NO_CAPTURE) return
        out += CommandRouteEffect.RouteNotAcquired(startCapture)
        startCapture = NO_CAPTURE
    }

    private fun dropTagged(captureGeneration: Long) {
        if (captureGeneration != NO_CAPTURE) out += CommandRouteEffect.RouteNotAcquired(captureGeneration)
    }

    private fun startTimer(timer: CommandRouteTimer, delayMs: Long) {
        val token = ++nextTimerToken
        running[timer] = token
        timers.schedule(timer, delayMs, token)
    }

    private fun cancelTimer(timer: CommandRouteTimer) {
        running.remove(timer)
    }

    private inline fun emit(block: () -> Unit): List<CommandRouteEffect> {
        out.clear()
        block()
        return out.toList()
    }

    companion object {
        /** A start that the caller does not track: its route effects carry no capture identity. */
        const val NO_CAPTURE = -1L
    }
}
