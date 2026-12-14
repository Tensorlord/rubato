package io.github.tensorlord.rubato

/** Platform reads are set by the test; the request and clear calls are recorded. */
internal class FakeRoutePlatform(var pair: CurrentScoPair<*>?) : CommandRoutePlatform {
    var permission = true
    var mode = AudioModeRead.NORMAL
    var device = CommunicationDeviceRead.NOT_SCO
    var requestAccepted = true
    var requestFailure: RuntimeException? = null
    var requests = 0
    var clears = 0

    override fun recordPermissionGranted() = permission
    override fun audioMode() = mode
    override fun communicationDevice() = device
    override fun currentScoPair() = pair
    override fun requestCommunicationDevice(pair: CurrentScoPair<*>): Boolean {
        requestFailure?.let { throw it }
        if (requestAccepted) requests++
        return requestAccepted
    }
    override fun clearCommunicationDevice() { clears++ }
}

/**
 * Drives [CommandRouteLifecycle] through the named inputs of the route
 * lifecycle table. Timers fire only when the test fires them, with the token
 * most recently scheduled for that timer (a stale or never scheduled timer
 * fires with a token the lifecycle must treat as void).
 */
internal class CommandRouteDriver {
    val platform = FakeRoutePlatform(fixturePair())
    val scheduled = mutableMapOf<CommandRouteTimer, Pair<Long, Long>>()
    val lifecycle = CommandRouteLifecycle(routeFixtureDeadlines(), platform) { timer, delayMs, token ->
        scheduled[timer] = delayMs to token
    }
    val effects = mutableListOf<CommandRouteEffect>()

    val state get() = lifecycle.state

    fun step(action: CommandRouteLifecycle.() -> List<CommandRouteEffect>): List<CommandRouteEffect> =
        lifecycle.action().also { effects += it }

    fun fire(timer: CommandRouteTimer): List<CommandRouteEffect> =
        step { timerFired(timer, scheduled[timer]?.second ?: VOID_TOKEN) }

    fun tap(captureGeneration: Long = CommandRouteLifecycle.NO_CAPTURE) =
        step { start(CommandStartTrigger.EXPLICIT, captureGeneration) }
    fun callback(read: CommunicationDeviceRead): List<CommandRouteEffect> {
        platform.device = read
        return step { communicationDeviceChanged() }
    }
    fun mode(read: AudioModeRead): List<CommandRouteEffect> {
        platform.mode = read
        return step { audioModeChanged() }
    }
    fun verified(verification: InputKindVerification = InputKindVerification.VERIFIED) =
        step { recorderVerified(generation, verification) }
    fun readerExit() = step { commandReaderExited(generation) }
    fun wakeListening(verification: InputKindVerification = InputKindVerification.VERIFIED): List<CommandRouteEffect> {
        step { wakeReaderStarted() }
        return step { wakeVerified(verification) }
    }
    fun wakeExit() = step { otherReaderExited(OtherMicrophoneReader.WAKE) }
    fun finished() = step { commandFinished() }

    /** Runs [block] and returns its effects plus the request and clear calls it made, as sorted tokens. */
    fun observe(block: CommandRouteDriver.() -> Unit): List<String> {
        val requests = platform.requests
        val clears = platform.clears
        val before = effects.size
        block()
        return tokens(effects.subList(before, effects.size).toList(), platform.requests - requests, platform.clears - clears)
    }

    /** Named starting points of the table; each is reached only through lifecycle inputs. */
    fun setup(name: String): CommandRouteDriver {
        step { initialSnapshot() }
        step { setWakeEnabled(true) }
        when (name) {
            "idle" -> Unit
            "idleWakeListening" -> wakeListening()
            "idleWakeStopping" -> { wakeListening(); step { wakeDetected() } }
            "idleInCall" -> { wakeListening(); mode(AudioModeRead.NOT_NORMAL); callback(CommunicationDeviceRead.SCO); wakeExit() }
            "released" -> released()
            "releasedWakeListening" -> { released(); wakeListening() }
            "releasedWakeStopping" -> { released(); wakeListening(); step { wakeDetected() } }
            "releasedInCall" -> {
                released(); wakeListening(); mode(AudioModeRead.NOT_NORMAL); callback(CommunicationDeviceRead.SCO); wakeExit()
            }
            "requested" -> requested()
            "connected" -> connected()
            "live" -> live()
            "stopping" -> stopping()
            "clearing" -> { stopping(); readerExit() }
            "clearingReaderUnreleased" -> { stopping(); fire(CommandRouteTimer.TEARDOWN) }
            "clearingAfterActivationExpiry" -> { requested(); fire(CommandRouteTimer.ACTIVATION); finished(); readerExit() }
            "unavailable" -> { stopping(); readerExit(); fire(CommandRouteTimer.RELEASE); platform.device = CommunicationDeviceRead.NOT_SCO }
            "unavailableReaderUnreleased" -> { stopping(); fire(CommandRouteTimer.TEARDOWN); fire(CommandRouteTimer.RELEASE) }
            "unavailableWakeRearmed" -> {
                stopping(); readerExit(); fire(CommandRouteTimer.RELEASE); fire(CommandRouteTimer.WAKE_REARM); wakeListening()
            }
            "stoppingInCall" -> { live(); mode(AudioModeRead.NOT_NORMAL); callback(CommunicationDeviceRead.SCO); finished() }
            "clearingInCall" -> { live(); mode(AudioModeRead.NOT_NORMAL); callback(CommunicationDeviceRead.SCO); finished(); readerExit() }
            "unavailableInCall" -> {
                live(); mode(AudioModeRead.NOT_NORMAL); callback(CommunicationDeviceRead.SCO); finished(); readerExit()
                fire(CommandRouteTimer.RELEASE)
            }
            else -> throw IllegalArgumentException("unknown setup $name")
        }
        effects.clear()
        return this
    }

    fun requested() { tap(); verified() }
    fun connected() { requested(); callback(CommunicationDeviceRead.SCO) }
    fun live() { connected(); step { liveFrame(generation) } }
    /** A command that ended as a discarded utterance: the controller finished while the route is Stopping. */
    fun stopping() { live(); step { cancel() }; finished() }
    fun released() { live(); step { captureEnded(generation) }; readerExit(); callback(CommunicationDeviceRead.NOT_SCO); finished() }

    companion object {
        const val VOID_TOKEN = -1L

        fun tokens(produced: List<CommandRouteEffect>, requests: Int, clears: Int): List<String> =
            (List(requests) { "request" } + List(clears) { "clear" } + produced.map(::token)).sorted()

        fun token(effect: CommandRouteEffect): String = when (effect) {
            is CommandRouteEffect.StartCommandRecorder -> "startRecorder"
            is CommandRouteEffect.StopCommandReader -> "stopReader"
            is CommandRouteEffect.ReadyCue -> "cue"
            is CommandRouteEffect.CommandEnded -> "ended:" + effect.outcome.name.lowercase()
            is CommandRouteEffect.StartPhoneFallback -> "fallback"
            is CommandRouteEffect.PhoneFallbackAdmitted -> "fallbackAdmitted"
            CommandRouteEffect.StopPhoneFallback -> "stopFallback"
            CommandRouteEffect.StopWake -> "stopWake"
            is CommandRouteEffect.ForeignHolderChanged -> if (effect.held) "foreignHeld" else "foreignCleared"
            is CommandRouteEffect.WakeRearmAllowed -> if (effect.verifiedBuiltInRequired) "wakeRearmVerified" else "wakeRearm"
            is CommandRouteEffect.RouteSettled -> if (effect.released) "settledReleased" else "settledUnavailable"
            is CommandRouteEffect.RouteNotAcquired -> "routeNotAcquired"
            CommandRouteEffect.UseBuiltInCommandPath -> "builtInPath"
        }
    }
}

/** The unique current pair of the independently authored pair fixture. */
internal fun fixturePair(): CurrentScoPair<*> {
    val row = CommandRouteDriver::class.java.getResourceAsStream("/current_sco_pair_cases.yaml")!!
        .bufferedReader().readLines().single { it.startsWith("uniqueMatching:") }
        .substringAfter(":").trim().split("|")
    fun device(field: String): CurrentScoDevice<Unit> = field.split("@").let { CurrentScoDevice(Unit, it[0].toInt(), it[1]) }
    return checkNotNull(uniqueCurrentScoPair(listOf(device(row[0])), listOf(device(row[1]))))
}

/** Deadlines of the valid synthetic manifest row (voice_audio_routing_cases.yaml). */
internal fun routeFixtureDeadlines(): CommandRouteDeadlines = validRoutingConfiguration().routeDeadlines()

internal fun validRoutingConfiguration(): VoiceAudioRoutingConfiguration {
    val row = routingCaseRows().single { it.first == "valid" }.second
    return VoiceAudioRoutingConfiguration.parse(routingValues(row), routingDeadlines(row), row[10].toLong())
}

internal fun routingCaseRows(): List<Pair<String, List<String>>> =
    CommandRouteDriver::class.java.getResourceAsStream("/voice_audio_routing_cases.yaml")!!
        .bufferedReader().readLines().filter { it.isNotBlank() && !it.startsWith("#") }
        .map { row -> row.substringBefore(":").trim() to row.substringAfter(":").trim().split("|") }

internal val ROUTING_VALUE_NAMES = listOf(
    "routeReleaseDeadlineMs", "routeQuietIntervalMs", "wakeRearmWithoutReleaseDeadlineMs",
    "firstLiveFrameDeadlineMs",
    "automaticAcquisitionAttemptsPerEligibilityEvent", "unknownStateSnapshotRetries", "headsetCommandCaptureEnabled",
)

internal fun routingValues(fields: List<String>): Map<String, Any?> {
    val values = mutableMapOf<String, Any?>("schema" to fields[0])
    ROUTING_VALUE_NAMES.forEachIndexed { index, key ->
        val token = fields[index + 3]
        if (token != "-") values[key] = token.toLongOrNull() ?: token.toBooleanStrictOrNull() ?: token
    }
    return values
}

internal fun routingDeadlines(fields: List<String>) = CaptureDeadlines(fields[2].toLong(), fields[1].toLong())
