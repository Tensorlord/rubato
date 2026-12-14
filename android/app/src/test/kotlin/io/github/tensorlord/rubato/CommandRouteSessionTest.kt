package io.github.tensorlord.rubato

import java.util.Collections
import java.util.concurrent.Callable
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CommandRouteSessionTest {
    /** Runs posted events (execute schedules them with no delay) and holds every timer. */
    private class HeldTimerExecutor : ScheduledThreadPoolExecutor(1) {
        override fun schedule(command: Runnable, delay: Long, unit: TimeUnit): ScheduledFuture<*> =
            if (delay == 0L) super.schedule(command, 0, unit) else super.schedule(command, HELD_HOURS, TimeUnit.HOURS)
        override fun <V> schedule(callable: Callable<V>, delay: Long, unit: TimeUnit): ScheduledFuture<V> =
            if (delay == 0L) super.schedule(callable, 0, unit) else super.schedule(callable, HELD_HOURS, TimeUnit.HOURS)
    }

    private class RecordingPlatform(private val fake: FakeRoutePlatform, private val calls: MutableList<String>) :
        CommandRoutePlatform {
        override fun recordPermissionGranted() = fake.recordPermissionGranted().also { calls += "permission" }
        override fun audioMode() = fake.audioMode().also { calls += "mode" }
        override fun communicationDevice() = fake.communicationDevice().also { calls += "device" }
        override fun currentScoPair() = fake.currentScoPair().also { calls += "pair" }
        override fun requestCommunicationDevice(pair: CurrentScoPair<*>) = fake.requestCommunicationDevice(pair).also { calls += "request" }
        override fun clearCommunicationDevice() { fake.clearCommunicationDevice(); calls += "clear" }
    }

    private val executor = HeldTimerExecutor()
    private val calls: MutableList<String> = Collections.synchronizedList(mutableListOf())
    private val fake = FakeRoutePlatform(fixturePair())
    private val effects: MutableList<CommandRouteEffect> = Collections.synchronizedList(mutableListOf())
    private val accepted: MutableList<Long> = Collections.synchronizedList(mutableListOf())
    private var onDevice: () -> Unit = {}
    @Volatile private var submit: ((ShortArray, Long) -> Boolean)? = null
    @Volatile private var fallbackSubmit: ((ShortArray, Long) -> Boolean)? = null
    @Volatile private var commandStopReason: RecorderStopReason? = null
    @Volatile private var commandStopMetrics: String? = null
    @Volatile private var commandExit: CompletableFuture<Unit>? = null
    @Volatile private var fallbackExit: CompletableFuture<Unit>? = null
    private val diagnosticLines: MutableList<String> = Collections.synchronizedList(mutableListOf())
    @Volatile private var nowMs = 1_000L
    private val fallbackStarting = CountDownLatch(1)
    private val allowFallbackVerification = CountDownLatch(1)

    private val session = CommandRouteSession(
        validRoutingConfiguration(), RecordingPlatform(fake, calls),
        listeners = { _, device, _ ->
            calls += "register"
            onDevice = device
            AutoCloseable { calls += "unregister" }
        },
        executor = executor,
        commandRecorderFactory = { _, frameSubmit, _ ->
            submit = frameSubmit
            object : OpenWakeWordAudioCaptureHandle {
                override val readerExitedAndReleased = CompletableFuture<Unit>().also { commandExit = it }
                override val inputKindVerification = InputKindVerification.VERIFIED
                override val stopReason get() = commandStopReason
                override val stopMetrics get() = commandStopMetrics
                override fun start() = true
                override fun stop() { readerExitedAndReleased.complete(Unit) }
            }
        },
        fallbackRecorderFactory = { frameSubmit, _ ->
            fallbackSubmit = frameSubmit
            object : OpenWakeWordAudioCaptureHandle {
                override val readerExitedAndReleased = CompletableFuture<Unit>().also { fallbackExit = it }
                override val inputKindVerification = InputKindVerification.VERIFIED
                override fun start(): Boolean {
                    fallbackStarting.countDown()
                    check(allowFallbackVerification.await(2, TimeUnit.SECONDS))
                    return true
                }
                override fun stop() { readerExitedAndReleased.complete(Unit) }
            }
        },
        frames = { generation, _, _, _ -> accepted += generation; true },
        effects = { effects += it },
        diagnosticLog = { diagnosticLines += it },
        monotonicMs = { nowMs },
    )

    @After
    fun shutdown() {
        allowFallbackVerification.countDown()
        executor.shutdownNow()
    }

    private fun drain() {
        executor.submit {}.get(1, TimeUnit.SECONDS)
    }

    private fun awaitState(state: CommandRouteState) {
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (session.state != state && System.nanoTime() < limit) Thread.sleep(5)
        assertEquals(state, session.state)
    }

    @Test
    fun listeners_are_registered_before_the_initial_snapshot() {
        session.open()
        drain()
        assertEquals("register", calls.first())
        assertTrue(calls.indexOf("mode") > calls.indexOf("register"))
        session.close()
        drain()
        assertEquals("unregister", calls.last())
    }

    /** The recorder verified on its own thread; the connect edge arrives through the listener. */
    private fun reachConnected() {
        awaitState(CommandRouteState.REQUESTED)
        fake.device = CommunicationDeviceRead.SCO
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (session.state != CommandRouteState.CONNECTED && System.nanoTime() < limit) {
            onDevice()
            drain()
        }
        assertEquals(CommandRouteState.CONNECTED, session.state)
    }

    @Test
    fun frames_before_connected_are_discarded_and_the_first_frame_with_data_after_connected_gives_the_cue() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        assertEquals(1, fake.requests)
        val frameSubmit = checkNotNull(submit)
        // Before Connected a frame with data gives no cue, whatever its level.
        frameSubmit(shortArrayOf(7), 0L)
        awaitState(CommandRouteState.REQUESTED)
        // 120 ms after the request call the connect edge arrives.
        nowMs += 120L
        reachConnected()
        assertTrue(accepted.isEmpty())
        // A frame of zeros after Connected is kept but is no cue: no data flows yet.
        frameSubmit(ShortArray(512), 1L)
        drain()
        assertEquals(CommandRouteState.CONNECTED, session.state)
        assertEquals(emptyList<String>(), diagnosticLines.toList())
        assertEquals(0, effects.count { it is CommandRouteEffect.ReadyCue })
        // 250 ms after Connected began, a frame whose only non-zero sample is -1 (the quietest) gives the cue.
        nowMs += 250L
        frameSubmit(shortArrayOf(0, -1), 2L)
        drain()
        assertEquals(CommandRouteState.LIVE, session.state)
        assertEquals(
            listOf("ready cue ms_req_connected=120 ms_from_connected=250 peak=1"),
            diagnosticLines.toList(),
        )
        assertEquals(1, effects.count { it is CommandRouteEffect.ReadyCue })
        assertEquals(listOf(1L, 1L), accepted.toList())
        // The cue is given once: later frames with data raise nothing.
        frameSubmit(shortArrayOf(900), 3L)
        drain()
        assertEquals(1, effects.count { it is CommandRouteEffect.ReadyCue })
        assertEquals(1, diagnosticLines.size)
    }

    /**
     * An event that publishes the state between the reader raising the cue and the posted liveFrame running sees the
     * lifecycle still Connected. It must not wait for a cue again: the next frame with data would log a second one.
     */
    @Test
    fun a_publish_between_the_cue_and_its_live_frame_does_not_log_a_second_cue() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        val frameSubmit = checkNotNull(submit)
        reachConnected()
        val held = CountDownLatch(1)
        executor.execute { held.await() }
        session.setWakeEnabled(true)
        executor.execute { frameSubmit(shortArrayOf(5), 2L) }

        frameSubmit(shortArrayOf(5), 1L)
        held.countDown()
        drain()
        awaitState(CommandRouteState.LIVE)

        assertEquals(1, diagnosticLines.count { it.startsWith("ready cue") })
        assertEquals(1, effects.count { it is CommandRouteEffect.ReadyCue })
    }

    @Test
    fun the_reader_exit_logs_the_frames_counted_before_and_after_connected_and_the_longest_zero_run() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        val frameSubmit = checkNotNull(submit)
        frameSubmit(shortArrayOf(7), 0L)
        frameSubmit(ShortArray(512), 1L)
        awaitState(CommandRouteState.REQUESTED)
        nowMs += 120L
        reachConnected()
        // After Connected: zero, data (the cue), three zeros, data. The zero run across Connected is 2, the last is 3.
        for ((index, samples) in listOf(
            ShortArray(512), shortArrayOf(0, -1), ShortArray(512), ShortArray(512), ShortArray(512), shortArrayOf(5),
        ).withIndex()) {
            frameSubmit(samples, 2L + index)
        }
        drain()
        diagnosticLines.clear()

        checkNotNull(commandExit).complete(Unit)
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (diagnosticLines.isEmpty() && System.nanoTime() < limit) Thread.sleep(5)

        assertEquals(
            listOf(
                "command frame summary ms_req_connected=120 zero_before_connected=1 zero_after_connected=4 " +
                    "max_zero_run=3 frames_after_connected=6",
            ),
            diagnosticLines.toList(),
        )
    }

    @Test
    fun a_link_that_delivers_only_zero_frames_never_gives_the_cue() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        val frameSubmit = checkNotNull(submit)
        reachConnected()

        repeat(4) { frameSubmit(ShortArray(512), it.toLong()) }
        drain()

        assertEquals(CommandRouteState.CONNECTED, session.state)
        assertEquals(0, effects.count { it is CommandRouteEffect.ReadyCue })
        assertEquals(emptyList<String>(), diagnosticLines.toList())
        // The deadline that ends this attempt as no live audio is the lifecycle's (first_live_frame_expiry tests).
        checkNotNull(commandExit).complete(Unit)
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (diagnosticLines.isEmpty() && System.nanoTime() < limit) Thread.sleep(5)
        assertEquals(
            listOf(
                "command frame summary ms_req_connected=0 zero_before_connected=0 zero_after_connected=4 " +
                    "max_zero_run=4 frames_after_connected=4",
            ),
            diagnosticLines.toList(),
        )
    }

    @Test
    fun a_command_reader_that_stops_by_itself_ends_the_command_with_the_reason_it_named() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        assertEquals(CommandRouteState.REQUESTED, session.state)

        commandStopReason = RecorderStopReason.TIMESTAMP_INVALID
        commandStopMetrics = "reads=5 rej_behind_read=1"
        checkNotNull(commandExit).complete(Unit)

        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (effects.none { it is CommandRouteEffect.CommandEnded } && System.nanoTime() < limit) Thread.sleep(5)
        assertEquals(
            CommandRouteEffect.CommandEnded(
                CommandOutcome.READER_FAILED, null, RecorderStopReason.TIMESTAMP_INVALID, "reads=5 rej_behind_read=1",
            ),
            effects.filterIsInstance<CommandRouteEffect.CommandEnded>().single(),
        )
    }

    /** A headset loss after Connected, then the release edge: the lifecycle starts the labelled phone fallback reader. */
    private fun reachStartedFallback() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        fake.device = CommunicationDeviceRead.SCO
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (session.state != CommandRouteState.CONNECTED && System.nanoTime() < limit) {
            onDevice()
            drain()
        }
        assertEquals(CommandRouteState.CONNECTED, session.state)
        fake.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        session.commandFinished()
        drain()
        // Reader exit causes clear; a fresh callback supplies the release edge.
        drain()
        onDevice()
        drain()
        assertTrue(fallbackStarting.await(2, TimeUnit.SECONDS))
    }

    private fun awaitFallbackAdmitted() {
        allowFallbackVerification.countDown()
        val admissionDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        // The executor appends while the test reads: iterate a copy.
        while (effects.toList().none { it is CommandRouteEffect.PhoneFallbackAdmitted } && System.nanoTime() < admissionDeadline) {
            drain()
        }
        assertTrue(effects.toList().any { it is CommandRouteEffect.PhoneFallbackAdmitted })
    }

    @Test
    fun fallback_frames_are_discarded_until_admitted_and_after_cancel() {
        reachStartedFallback()
        val frame = checkNotNull(fallbackSubmit)
        assertTrue(frame(shortArrayOf(1), 1L))
        assertTrue(accepted.isEmpty())
        awaitFallbackAdmitted()
        assertTrue(frame(shortArrayOf(2), 2L))
        assertEquals(listOf(1L), accepted.toList())
        session.cancel()
        drain()
        assertTrue(frame(shortArrayOf(3), 3L))
        assertEquals(listOf(1L), accepted.toList())
    }

    /**
     * A reader whose platform release failed after its thread exited is still an exit: otherwise the lifecycle owns a
     * reader forever and every later forwarded tap ends as microphone_owner until the process restarts.
     */
    @Test
    fun a_command_reader_whose_release_failed_still_exits_for_the_lifecycle() {
        session.open()
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        assertEquals(CommandRouteState.REQUESTED, session.state)

        checkNotNull(commandExit).completeExceptionally(IllegalStateException("release failed"))

        awaitState(CommandRouteState.CLEARING)
        assertEquals(1, fake.clears)
        assertEquals(
            1, effects.toList().count { it is CommandRouteEffect.CommandEnded && it.outcome == CommandOutcome.READER_FAILED },
        )
        assertTrue(diagnosticLines.contains("command reader exit release_confirmed=0"))
    }

    @Test
    fun a_phone_fallback_reader_whose_release_failed_still_exits_for_the_lifecycle() {
        reachStartedFallback()
        awaitFallbackAdmitted()
        assertEquals(WakeAdmission.DENIED, session.wakeAdmission())

        checkNotNull(fallbackExit).completeExceptionally(IllegalStateException("release failed"))

        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
        while (session.wakeAdmission() == WakeAdmission.DENIED && System.nanoTime() < limit) {
            drain()
            Thread.sleep(5)
        }
        assertEquals(WakeAdmission.ALLOWED, session.wakeAdmission())
        assertTrue(diagnosticLines.contains("phone fallback reader exit release_confirmed=0"))
    }

    @Test
    fun settlementCarriesTheAcquisitionGenerationForReleaseAndExpiry() {
        // First route acquisition: generation 1 settles released on the release edge, not released at the deadline.
        val cases = mapOf("released" to (1L to true), "deadline" to (1L to false))
        for ((name, expected) in cases) {
            val driver = CommandRouteDriver().setup("clearing")
            val effects = when (name) {
                "released" -> driver.callback(CommunicationDeviceRead.NOT_SCO)
                "deadline" -> driver.fire(CommandRouteTimer.RELEASE)
                else -> error("unknown fixture $name")
            }
            val settled = effects.filterIsInstance<CommandRouteEffect.RouteSettled>().single()
            assertEquals(expected.first, settled.generation)
            assertEquals(expected.second, settled.released)
        }
    }

    /**
     * A wake recorder opened between another app's hold and the listener callback that reports it is moved to the
     * headset input by the platform: the gate refuses on a fresh read and the lifecycle learns of the hold.
     */
    @Test
    fun theWakeGateRefusesOnAFreshScoReadAheadOfTheListenerCallback() {
        session.open()
        session.setWakeEnabled(true)
        drain()
        assertEquals(WakeAdmission.ALLOWED, session.wakeAdmission())
        fake.device = CommunicationDeviceRead.SCO
        assertEquals(WakeAdmission.DENIED, session.wakeAdmission())
        drain()
        assertTrue(effects.contains(CommandRouteEffect.ForeignHolderChanged(held = true)))
        assertEquals(WakeAdmission.DENIED, session.wakeAdmission())
    }

    /** The log lines hold closed key=value fields only: the reason, the route before and after, the time to re-arm. */
    @Test
    fun aForeignHoldLogsReasonRoutesAndTheMillisecondsToRearmAndNothingElse() {
        session.open()
        session.setWakeEnabled(true)
        session.wakeReaderStarted(InputKindVerification.VERIFIED) {}
        drain()
        fake.device = CommunicationDeviceRead.SCO
        onDevice()
        drain()
        nowMs = 5_000L
        fake.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        session.wakeReaderExited()
        drain()
        nowMs = 5_250L
        session.wakeReaderStarted(InputKindVerification.VERIFIED) {}
        drain()
        assertEquals(
            listOf(
                "foreign holder held reason=communication_device_sco wake_stopped=true route_before=built_in route_after=sco",
                "foreign holder cleared reason=communication_device_released route_before=sco route_after=built_in",
                "foreign holder wake rearmed ms_to_rearm=250 route_after=built_in",
            ),
            diagnosticLines.toList(),
        )
        val closedGrammar = Regex("[a-z ]+( [a-z_]+=[a-z0-9_]+)+")
        assertTrue(diagnosticLines.all { closedGrammar.matches(it) })
    }

    /** The time to re-arm is the wait from the clear edge to the wake reader that re-arms, not a whole command. */
    @Test
    fun aHoldClearedAtTheIdleGateLogsNoTimeToRearmForTheWakeStartAfterTheCommand() {
        session.open()
        session.setWakeEnabled(true)
        drain()
        fake.device = CommunicationDeviceRead.SCO
        onDevice()
        drain()
        // The holder left before its callback arrived: the start's Idle gate finds nothing of it and clears the hold.
        fake.device = CommunicationDeviceRead.NOT_SCO
        nowMs = 2_000L
        session.start(CommandStartTrigger.EXPLICIT)
        drain()
        assertEquals(1, fake.requests)
        nowMs = 9_000L
        session.wakeReaderStarted(InputKindVerification.VERIFIED) {}
        drain()
        assertEquals(
            listOf(
                "foreign holder held reason=communication_device_sco wake_stopped=false route_before=built_in route_after=sco",
                "foreign holder cleared reason=communication_device_released route_before=sco route_after=built_in",
            ),
            diagnosticLines.toList(),
        )
    }

    private companion object {
        const val HELD_HOURS = 1L
    }
}
