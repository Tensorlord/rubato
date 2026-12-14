package io.github.tensorlord.rubato

import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ScheduledThreadPoolExecutor

/** Delivery on the platform main thread to the attached Dart listener. */
internal class MainThreadPcmEventPort : PcmEventPort {
    private val handler = Handler(Looper.getMainLooper())
    @Volatile private var sink: EventChannel.EventSink? = null
    @Volatile override var epoch = 0L
        private set
    override val attached: Boolean get() = sink != null

    /** Main thread only. */
    fun attach(value: EventChannel.EventSink) {
        epoch++
        sink = value
    }

    /** Main thread only. */
    fun detach() {
        epoch++
        sink = null
    }

    override fun post(task: (PcmMessageSink?) -> Unit) {
        handler.post {
            val current = sink
            task(current?.let { target -> PcmMessageSink { message -> target.success(message) } })
        }
    }

    fun runOnMain(task: () -> Unit) {
        handler.post(task)
    }
}

/**
 * Flutter binding of [CommandPcmTransport]: PCM batches go out on the event channel, credit
 * acknowledgements, capture opening and cancellation come in on the method channel. The route
 * session behind a command capture opens only when availability (API level, manifest, rollout)
 * admits it; otherwise `open` answers `not_in_use` and Dart keeps using its ordinary recorder.
 */
internal object CommandPcmChannel {
    const val CHANNEL_NAME = "rubato/command_pcm"
    const val EVENT_CHANNEL_NAME = "rubato/command_pcm/events"

    private class Runtime(
        val configuration: PcmTransportConfiguration,
        val utteranceMaxMs: Long,
        val transport: CommandPcmTransport,
    )

    private val port = MainThreadPcmEventPort()
    private val scheduler = ScheduledThreadPoolExecutor(1) { runnable ->
        Thread(runnable, "pcm-transport-deadline").apply { isDaemon = true }
    }
    @Volatile private var runtime: Runtime? = null
    /** The cap Dart's `routing` query named; known before any wake or command start of the process. */
    @Volatile private var routingUtteranceMaxMs: Long? = null

    /**
     * The route session's wake gate for a wake start, opening the session (its listeners and lifecycle) at the first
     * wake start when headset command capture is admitted. The session must not wait for the first command: before
     * it, no foreign hold is seen and wake meets the platform's input move unprotected.
     */
    fun wakeGate(context: Context): CommandRouteWakeGate? {
        val utteranceMaxMs = runtime?.utteranceMaxMs ?: routingUtteranceMaxMs ?: return CommandRouteSessions.current
        val current = try {
            runtimeFor(context.applicationContext, utteranceMaxMs)
        } catch (_: Exception) {
            return CommandRouteSessions.current
        }
        return current.transport.wakeGate()
    }

    fun register(messenger: BinaryMessenger, context: Context) {
        CommandRouteSessions.wakeGateOpener = ::wakeGate
        EventChannel(messenger, EVENT_CHANNEL_NAME).setStreamHandler(
            object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) = port.attach(events)

                override fun onCancel(arguments: Any?) {
                    port.detach()
                    runtime?.transport?.listenerDetached()
                }
            },
        )
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                "open" -> open(context.applicationContext, call.arguments, result)
                "routing" -> routing(context.applicationContext, call.arguments, result)
                "acknowledge" -> acknowledge(call.arguments, result)
                "cancel" -> cancel(call.arguments, result)
                "commandFinished" -> {
                    val session = CommandRouteSessions.current
                    // Intent first: wake re-arm is offered only to a lifecycle that knows wake is wanted.
                    CommandPcmProtocol.parseWakeWanted(call.arguments)?.let { session?.setWakeEnabled(it) }
                    session?.commandFinished()
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun open(context: Context, arguments: Any?, result: MethodChannel.Result) {
        val request = CommandPcmProtocol.parseOpen(arguments)
        if (request == null) {
            result.error("invalid_argument", "unsupported open request", null)
            return
        }
        if (!port.attached) {
            result.success(CommandPcmProtocol.notInUse("no_listener"))
            return
        }
        val current = try {
            runtimeFor(context, request.utteranceMaxMs)
        } catch (_: Exception) {
            result.success(CommandPcmProtocol.notInUse("transport_configuration"))
            return
        }
        current.transport.open(request.purpose, request.trigger, request.captureGeneration) { reply ->
            port.runOnMain { result.success(CommandPcmProtocol.encode(reply, current.configuration)) }
        }
    }

    /** Static per process: API level, manifest and rollout decide whether a command capture is routed. */
    private fun routing(context: Context, arguments: Any?, result: MethodChannel.Result) {
        val utteranceMaxMs = CommandPcmProtocol.parseRoutingQuery(arguments)
        if (utteranceMaxMs == null) {
            result.error("invalid_argument", "unsupported routing request", null)
            return
        }
        val availability = CommandRouteAvailability.evaluate(Build.VERSION.SDK_INT) {
            VoiceAudioRoutingConfiguration.load(context, utteranceMaxMs)
        }
        if (availability is CommandRouteAvailability.Available) routingUtteranceMaxMs = utteranceMaxMs
        result.success(CommandPcmProtocol.routing(availability))
    }

    private fun acknowledge(arguments: Any?, result: MethodChannel.Result) {
        val ack = CommandPcmProtocol.parseAcknowledgement(arguments)
        if (ack == null) {
            result.error("invalid_argument", "unsupported acknowledgement", null)
            return
        }
        result.success(runtime?.transport?.acknowledge(ack.purpose, ack.generation, ack.sequence) ?: false)
    }

    private fun cancel(arguments: Any?, result: MethodChannel.Result) {
        val generation = CommandPcmProtocol.parseGeneration(arguments)
        val current = runtime
        if (generation == null) {
            result.error("invalid_argument", "unsupported cancel request", null)
        } else if (current == null) {
            result.success(mapOf("released" to true))
        } else {
            current.transport.cancel(generation) { released ->
                port.runOnMain { result.success(mapOf("released" to released)) }
            }
        }
    }

    @Synchronized
    private fun runtimeFor(context: Context, utteranceMaxMs: Long): Runtime {
        runtime?.let {
            require(it.utteranceMaxMs == utteranceMaxMs) { "utterance cap changed" }
            return it
        }
        val configuration = PcmTransportConfiguration.load(context, utteranceMaxMs)
        val deadlines = CaptureDeadlines.load(context)
        lateinit var created: CommandPcmTransport
        created = CommandPcmTransport(
            configuration, port, scheduler, deadlines.teardownMs,
            routeSession = {
                CommandRouteSessions.open(context, utteranceMaxMs, created, created::onEffect)
            },
            builtInRecorderFactory = { submit, onFailure ->
                RoutedAudioRecord(
                    context, BUILT_IN_CLOCK_OFFSET_US, { true }, submit, onFailure,
                    routeActivationDeadlineMs = deadlines.routeActivationMs,
                )
            },
            routeEffects = VoiceServiceChannel::notifyRouteEffect,
        )
        return Runtime(configuration, utteranceMaxMs, created).also { runtime = it }
    }

    /** Frames carry the native monotonic clock; no Dart clock origin applies. */
    private const val BUILT_IN_CLOCK_OFFSET_US = 0L
}
