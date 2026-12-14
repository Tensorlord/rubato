package io.github.tensorlord.rubato

import android.content.Context
import android.media.AudioDeviceInfo
import android.os.Build
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ExecutionException
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import kotlin.math.abs

/** Receives command PCM from Connected on; frames read before Connected never reach it. */
internal fun interface CommandFrameSink {
    fun accept(generation: Long, samples: ShortArray, captureStartUs: Long, phoneFallback: Boolean): Boolean
}

/** Starts a recorder for the command route; `onFailure` receives the recorder's fixed failure type. */
internal typealias CommandRecorderFactory =
    (pair: CurrentScoPair<*>, submit: (ShortArray, Long) -> Boolean, onFailure: (String) -> Unit) -> OpenWakeWordAudioCaptureHandle

internal typealias PhoneFallbackRecorderFactory =
    (submit: (ShortArray, Long) -> Boolean, onFailure: (String) -> Unit) -> OpenWakeWordAudioCaptureHandle

/** Wake-side view of the route for the native wake channel. */
internal interface CommandRouteWakeGate {
    fun wakeAdmission(): WakeAdmission
    /** A wake start was refused at this gate: wake is wanted, so the next admission edge offers it. */
    fun wakeStartRefused()
    /** A wake recorder started; [stop] stops it when the lifecycle needs the microphone or refuses it. */
    fun wakeReaderStarted(verification: InputKindVerification, stop: () -> Unit)
    fun wakeReaderExited()
}

/**
 * The command-capture route seam. Every lifecycle event runs on one executor
 * thread in arrival order, timers included. Platform listeners are registered
 * before the initial snapshot. Callers integrate the controller (start, cancel,
 * commandFinished), the service (stop, permission) and the transport (frames).
 */
internal class CommandRouteSession(
    configuration: VoiceAudioRoutingConfiguration,
    private val platform: CommandRoutePlatform,
    private val listeners: CommandRouteListeners,
    private val executor: ScheduledExecutorService,
    private val commandRecorderFactory: CommandRecorderFactory,
    private val fallbackRecorderFactory: PhoneFallbackRecorderFactory,
    private val frames: CommandFrameSink,
    private val effects: (CommandRouteEffect) -> Unit,
    /** Receives numeric-only diagnostic lines (see [submitCommandFrame]); production logs them. */
    private val diagnosticLog: (String) -> Unit = {},
    /** Monotonic milliseconds; the origin is arbitrary. */
    private val monotonicMs: () -> Long = { TimeUnit.NANOSECONDS.toMillis(System.nanoTime()) },
) : CommandRouteWakeGate {
    private val lifecycle: CommandRouteLifecycle =
        CommandRouteLifecycle(configuration.routeDeadlines(), platform) { timer, delayMs, token ->
            executor.schedule({ apply(lifecycle().timerFired(timer, token)) }, delayMs, TimeUnit.MILLISECONDS)
        }
    private var registration: AutoCloseable? = null
    private val opened = CompletableFuture<Unit>()
    private var commandRecorder: OpenWakeWordAudioCaptureHandle? = null
    private var fallbackRecorder: OpenWakeWordAudioCaptureHandle? = null
    private var stopWake: (() -> Unit)? = null
    // Set at a foreign holder's clear edge, read when the wake reader that re-arms after it started.
    private var foreignHolderClearedAtMs: Long? = null

    // Published after every event for the reader threads and synchronous queries.
    @Volatile private var keptGeneration = NO_GENERATION
    @Volatile private var awaitingCueGeneration = NO_GENERATION
    // The generation whose cue the reader raised; the posted liveFrame may not have run yet, so state still says Connected.
    @Volatile private var cueRaisedGeneration = NO_GENERATION
    @Volatile private var attemptAccount: CommandFrameAccount? = null
    @Volatile private var fallbackGeneration = NO_GENERATION
    @Volatile private var admission = WakeAdmission.DENIED
    @Volatile var state = CommandRouteState.IDLE
        private set

    private fun lifecycle(): CommandRouteLifecycle = lifecycle

    fun open(): Unit = post {
        try {
            // Listeners first: a change between the snapshot and the registration is never lost.
            registration = listeners.register(
                executor,
                { post { apply(lifecycle.communicationDeviceChanged()) } },
                { post { apply(lifecycle.audioModeChanged()) } },
            )
            apply(lifecycle.initialSnapshot())
        } finally {
            opened.complete(Unit)
        }
    }

    /**
     * Waits (at most [timeoutMs]) until [open] has read the first snapshot, so that the admission the next wake start
     * reads is the platform's and not the initial refusal. Never call it on the route executor.
     */
    fun awaitOpened(timeoutMs: Long) {
        try {
            opened.get(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (_: TimeoutException) {
        } catch (_: ExecutionException) {
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    fun close(): Unit = post {
        apply(lifecycle.stop())
        registration?.close()
        registration = null
    }

    /** [captureGeneration] is the caller's own capture identity; settlement effects echo it. */
    fun start(
        trigger: CommandStartTrigger,
        captureGeneration: Long = CommandRouteLifecycle.NO_CAPTURE,
        beforeStart: () -> Unit = {},
    ): Unit = post {
        beforeStart()
        apply(lifecycle.start(trigger, captureGeneration))
    }
    fun wakeDetected(): Unit = post { apply(lifecycle.wakeDetected()) }
    fun commandFinished(): Unit = post { apply(lifecycle.commandFinished()) }
    fun captureEnded(generation: Long): Unit = post { apply(lifecycle.captureEnded(generation)) }
    fun cancel(): Unit = post { apply(lifecycle.cancel()) }

    /**
     * Cancels the command and completes once every recorder this session started has exited and
     * released. The request is cleared by the lifecycle, not by the caller's consumer.
     */
    fun cancelAndAwaitMicrophoneRelease(): CompletableFuture<Unit> {
        val released = CompletableFuture<Unit>()
        post {
            apply(lifecycle.cancel())
            val recorders = listOfNotNull(commandRecorder, fallbackRecorder).map { it.readerExitedAndReleased }
            CompletableFuture.allOf(*recorders.toTypedArray()).whenComplete { _, _ -> released.complete(Unit) }
        }
        return released
    }
    fun stop(): Unit = post { apply(lifecycle.stop()) }
    fun permissionLost(): Unit = post { apply(lifecycle.permissionLost()) }
    fun setWakeEnabled(enabled: Boolean): Unit = post { apply(lifecycle.setWakeEnabled(enabled)) }

    /**
     * The published admission, except that a fresh read of the communication device that is SCO while this app holds
     * no route is another app's hold: refused at once, ahead of the listener callback that would say the same. A wake
     * recorder opened in that window is moved to the headset input by the platform and ends as a failure.
     */
    override fun wakeAdmission(): WakeAdmission {
        val published = admission
        val holdsNoRoute = state == CommandRouteState.IDLE || state == CommandRouteState.RELEASED
        if (published != WakeAdmission.DENIED && holdsNoRoute && platform.communicationDevice() == CommunicationDeviceRead.SCO) {
            post { apply(lifecycle.communicationDeviceChanged()) }
            return WakeAdmission.DENIED
        }
        return published
    }

    override fun wakeStartRefused(): Unit = post { apply(lifecycle.wakeStartRefused()) }

    override fun wakeReaderStarted(verification: InputKindVerification, stop: () -> Unit): Unit = post {
        stopWake = stop
        apply(lifecycle.wakeReaderStarted())
        apply(lifecycle.wakeVerified(verification))
        foreignHolderClearedAtMs?.let { clearedAt ->
            foreignHolderClearedAtMs = null
            diagnosticLog(
                "foreign holder wake rearmed ms_to_rearm=${monotonicMs() - clearedAt} " +
                    "route_after=${if (verification == InputKindVerification.VERIFIED) "built_in" else "unverified"}",
            )
        }
    }

    override fun wakeReaderExited(): Unit = post {
        stopWake = null
        apply(lifecycle.otherReaderExited(OtherMicrophoneReader.WAKE))
    }

    private fun apply(produced: List<CommandRouteEffect>) {
        for (effect in produced) {
            when (effect) {
                is CommandRouteEffect.StartCommandRecorder -> {
                    // A command took the microphone: a hold the Idle gate cleared on the way is no re-arm to time.
                    foreignHolderClearedAtMs = null
                    startCommandRecorder(effect)
                }
                is CommandRouteEffect.StopCommandReader -> commandRecorder?.stop()
                is CommandRouteEffect.StartPhoneFallback -> startFallback(effect.generation)
                is CommandRouteEffect.PhoneFallbackAdmitted -> fallbackGeneration = effect.generation
                CommandRouteEffect.StopPhoneFallback -> {
                    fallbackGeneration = NO_GENERATION
                    fallbackRecorder?.stop()
                }
                CommandRouteEffect.StopWake -> stopWake?.invoke()
                is CommandRouteEffect.ForeignHolderChanged -> logForeignHolder(effect)
                else -> Unit
            }
            effects(effect)
        }
        publish()
    }

    /**
     * Closed `key=value` fields only: the reason, the route before and after, and later the time to re-arm. The route
     * fields name the communication route the edge moved between (`sco` while another app holds it, `built_in` for
     * no SCO device), not the wake recorder's input, so they are fixed by the edge also when no wake reader ran
     * (`wake_stopped=false`). The wake recorder's own input is `route_after` of the re-arm line.
     */
    private fun logForeignHolder(effect: CommandRouteEffect.ForeignHolderChanged) {
        if (effect.held) {
            foreignHolderClearedAtMs = null
            diagnosticLog(
                "foreign holder held reason=communication_device_sco wake_stopped=${effect.wakeStopped} " +
                    "route_before=built_in route_after=sco",
            )
        } else {
            foreignHolderClearedAtMs = monotonicMs()
            diagnosticLog("foreign holder cleared reason=communication_device_released route_before=sco route_after=built_in")
        }
    }

    private fun publish() {
        // Before the cue wait is published, so a reader that sees it also sees when Connected began.
        if (lifecycle.state == CommandRouteState.CONNECTED && state != CommandRouteState.CONNECTED) {
            attemptAccount?.connected(monotonicMs())
        }
        state = lifecycle.state
        admission = lifecycle.wakeAdmission()
        val generation = lifecycle.generation
        keptGeneration = when (lifecycle.state) {
            CommandRouteState.CONNECTED, CommandRouteState.LIVE -> generation
            else -> NO_GENERATION
        }
        awaitingCueGeneration =
            if (lifecycle.state == CommandRouteState.CONNECTED && cueRaisedGeneration != generation) generation else NO_GENERATION
    }

    private fun startCommandRecorder(effect: CommandRouteEffect.StartCommandRecorder) {
        val generation = effect.generation
        val account = CommandFrameAccount(requestedAtMs = monotonicMs())
        attemptAccount = account
        val recorder = commandRecorderFactory(
            effect.pair,
            { samples, startUs -> submitCommandFrame(generation, account, samples, startUs) },
            { failure -> if (failure == RoutedAudioRecord.SILENCED_FAILURE) post { apply(lifecycle.captureSilenced()) } },
        )
        commandRecorder = recorder
        recorder.readerExitedAndReleased.whenComplete { _, error ->
            // The reader thread has exited either way (the lifetime completes once, from the thread that read), so the
            // exit is always posted: a platform release that failed afterwards must not leave the lifecycle owning a
            // reader forever (every later tap would end as microphone_owner until the process restarts). The transport
            // already answers Dart's cancel as released on such a completion; the next acquisition verifies its own
            // recorder. The reason was latched before the exit; the lifecycle uses it only for a reader that failed by itself.
            post {
                diagnosticLog("command frame summary ${account.summary()}")
                if (error != null) diagnosticLog("command reader exit release_confirmed=0")
                apply(lifecycle.commandReaderExited(generation, recorder.stopReason, recorder.stopMetrics))
            }
        }
        startOffExecutor("command-route-recorder-start") {
            if (recorder.start()) {
                val verification = recorder.inputKindVerification ?: InputKindVerification.UNVERIFIABLE
                post { apply(lifecycle.recorderVerified(generation, verification)) }
            }
        }
    }

    private fun startFallback(generation: Long) {
        // Startup can produce frames before the lifecycle receives verification.
        // Keep the reader running but discard those frames until admission.
        fallbackGeneration = NO_GENERATION
        val recorder = fallbackRecorderFactory(
            { samples, startUs -> fallbackGeneration != generation || frames.accept(generation, samples, startUs, true) },
            { failure -> if (failure == RoutedAudioRecord.SILENCED_FAILURE) post { apply(lifecycle.captureSilenced()) } },
        )
        fallbackRecorder = recorder
        recorder.readerExitedAndReleased.whenComplete { _, error ->
            if (fallbackGeneration == generation) fallbackGeneration = NO_GENERATION
            // As for the command reader: an exit whose platform release failed is still an exit.
            post {
                if (error != null) diagnosticLog("phone fallback reader exit release_confirmed=0")
                apply(lifecycle.otherReaderExited(OtherMicrophoneReader.PHONE_FALLBACK))
            }
        }
        startOffExecutor("command-route-fallback-start") {
            if (recorder.start()) {
                val verification = recorder.inputKindVerification ?: InputKindVerification.UNVERIFIABLE
                post { apply(lifecycle.fallbackVerified(verification)) }
            }
        }
    }

    /**
     * Frames before Connected are discarded. The ready cue is the first verified frame after Connected that
     * holds a non-zero sample: it proves that data flows, and it never rests on how loud the data is. The
     * numbers are logged as closed `key=integer` lines only (no audio): `ready cue ms_req_connected=N
     * ms_from_connected=N peak=N` (the time from the request to Connected, from Connected to the cue and the
     * largest sample magnitude of the frame that raised it, a level for the reader and not a decision), and
     * `command frame summary` (see [CommandFrameAccount]) when the reader exits.
     */
    private fun submitCommandFrame(
        generation: Long,
        account: CommandFrameAccount,
        samples: ShortArray,
        captureStartUs: Long,
    ): Boolean {
        val hasData = CommandFrameAccount.holdsData(samples)
        account.frame(hasData, afterConnected = keptGeneration == generation)
        if (hasData && awaitingCueGeneration == generation) {
            awaitingCueGeneration = NO_GENERATION
            cueRaisedGeneration = generation
            val peak = samples.maxOf { abs(it.toInt()) }
            diagnosticLog(
                "ready cue ms_req_connected=${account.requestToConnectedMs()} " +
                    "ms_from_connected=${account.sinceConnectedMs(monotonicMs())} peak=$peak",
            )
            post { apply(lifecycle.liveFrame(generation)) }
        }
        if (keptGeneration != generation) return true
        return frames.accept(generation, samples, captureStartUs, false)
    }

    private fun post(task: () -> Unit) {
        executor.execute(task)
    }

    private fun startOffExecutor(name: String, block: () -> Unit) {
        // Recorder start blocks until its input is verified or its own deadline passes.
        Thread(block, name).apply { isDaemon = true; start() }
    }

    private companion object {
        const val NO_GENERATION = -1L
    }
}

/** Opening result: a session, or the reason headset command capture stays off. */
internal sealed class CommandRouteOpening {
    data class Opened(val session: CommandRouteSession) : CommandRouteOpening()
    data class NotOpened(val reason: CommandRouteUnavailability) : CommandRouteOpening()
}

/** Process-wide route session; absent unless availability (API, manifest, rollout) admits it. */
internal object CommandRouteSessions {
    @Volatile var current: CommandRouteSession? = null
        private set

    /**
     * Opens the session for a wake start; installed by the PCM channel, which owns the transport the session feeds
     * (its frame sink and effects). Until it is installed only an already open session gates wake.
     */
    @Volatile var wakeGateOpener: ((Context) -> CommandRouteWakeGate?)? = null

    /** The wake gate for a wake start: the session, opened first when this is its first use. */
    fun wakeGate(context: Context): CommandRouteWakeGate? = wakeGateOpener?.invoke(context) ?: current

    @Synchronized
    fun open(
        context: Context,
        commandUtteranceMaxMs: Long,
        frames: CommandFrameSink,
        effects: (CommandRouteEffect) -> Unit,
    ): CommandRouteOpening {
        current?.let { return CommandRouteOpening.Opened(it) }
        val availability = CommandRouteAvailability.evaluate(Build.VERSION.SDK_INT) {
            VoiceAudioRoutingConfiguration.load(context, commandUtteranceMaxMs)
        }
        val configuration = when (availability) {
            is CommandRouteAvailability.Unavailable -> return CommandRouteOpening.NotOpened(availability.reason)
            is CommandRouteAvailability.Available -> availability.configuration
        }
        if (Build.VERSION.SDK_INT < CommandRouteAvailability.MIN_COMMUNICATION_DEVICE_API) {
            return CommandRouteOpening.NotOpened(CommandRouteUnavailability.API_LEVEL)
        }
        val platform = AndroidCommandRoutePlatform(context)
        val executor = ScheduledThreadPoolExecutor(1) { runnable ->
            Thread(runnable, "command-route").apply { isDaemon = true }
        }
        val session = CommandRouteSession(
            configuration, platform, platform, executor,
            commandRecorderFactory = { pair, submit, onFailure ->
                val input = pair.input.device as AudioDeviceInfo
                RoutedAudioRecord(
                    context, COMMAND_CLOCK_OFFSET_US, { true }, submit, onFailure,
                    OpenWakeWordSelectedRoute(
                        BLUETOOTH_SCO_ROUTE_KIND,
                        OpenWakeWordRouteDevice(input.id, input.type, input.sampleRates, input),
                        COMMAND_SAMPLE_RATE,
                    ),
                    routeActivationDeadlineMs = configuration.deadlines.routeActivationMs,
                    startsBeforeLinkUp = true,
                    // The headset HAL's timestamps are not trusted to stay valid.
                    timestamps = CaptureTimestampPolicy.HARDWARE_OR_CLOCK,
                )
            },
            fallbackRecorderFactory = { submit, onFailure ->
                RoutedAudioRecord(
                    context, COMMAND_CLOCK_OFFSET_US, { true }, submit, onFailure,
                    routeActivationDeadlineMs = configuration.deadlines.routeActivationMs,
                )
            },
            frames = frames,
            effects = effects,
            diagnosticLog = { line -> android.util.Log.i(RoutedAudioRecord.TAG, line) },
        )
        session.open()
        current = session
        return CommandRouteOpening.Opened(session)
    }

    @Synchronized
    fun close() {
        current?.close()
        current = null
    }

    /** Command frames carry the native monotonic clock; no Dart clock origin applies. */
    private const val COMMAND_CLOCK_OFFSET_US = 0L
    private const val COMMAND_SAMPLE_RATE = 16_000
}
