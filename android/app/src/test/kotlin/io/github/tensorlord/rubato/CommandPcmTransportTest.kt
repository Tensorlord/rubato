package io.github.tensorlord.rubato

import android.content.ContextWrapper
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Callable
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The transport over the real route session and lifecycle. Recorders and the platform are fakes;
 * the delivery thread is a queue the test drains, and the Dart consumer is the test, which
 * acknowledges (or does not) through the transport's public acknowledgement call.
 */
class CommandPcmTransportTest {
    /** Runs posted events immediately and keeps every timer until the test fires it by delay. */
    private class ManualTimerExecutor : ScheduledThreadPoolExecutor(1) {
        private val held = CopyOnWriteArrayList<Pair<Long, Runnable>>()

        override fun schedule(command: Runnable, delay: Long, unit: TimeUnit): ScheduledFuture<*> {
            if (delay == 0L) return super.schedule(command, 0, unit)
            held += unit.toMillis(delay) to command
            return super.schedule({}, HELD_HOURS, TimeUnit.HOURS)
        }

        override fun <V> schedule(callable: Callable<V>, delay: Long, unit: TimeUnit): ScheduledFuture<V> {
            if (delay == 0L) return super.schedule(callable, 0, unit)
            held += unit.toMillis(delay) to Runnable { callable.call() }
            return super.schedule(Callable<V> { null }, HELD_HOURS, TimeUnit.HOURS) as ScheduledFuture<V>
        }

        fun fire(delayMs: Long) {
            val timer = held.last { it.first == delayMs }
            execute(timer.second)
        }
    }

    /** The delivery thread: tasks wait until [drain] runs them with the attached sink. */
    private class QueuedPort : PcmEventPort {
        @Volatile override var epoch = 1L
        @Volatile override var attached = true
        private val queue = java.util.concurrent.LinkedBlockingQueue<(PcmMessageSink?) -> Unit>()
        val messages = CopyOnWriteArrayList<Map<String, Any?>>()

        override fun post(task: (PcmMessageSink?) -> Unit) {
            queue.add(task)
        }

        fun pending() = queue.size

        fun drain() {
            while (true) {
                val task = queue.poll() ?: return
                task(if (attached) PcmMessageSink { messages += it } else null)
            }
        }

        fun batches() = messages.filter { it["type"] == "batch" }
        fun events(type: String) = messages.filter { it["type"] == type }
    }

    private class FakeRecorder(val verification: InputKindVerification = InputKindVerification.VERIFIED) :
        OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = CompletableFuture<Unit>()
        @Volatile override var stopReason: RecorderStopReason? = null
        @Volatile override var stopMetrics: String? = null
        @Volatile var stopped = false
        @Volatile var starts = 0
        override val inputKindVerification get() = verification
        override fun start(): Boolean { starts++; return true }
        override fun stop() { stopped = true; readerExitedAndReleased.complete(Unit) }
    }

    private val executor = ManualTimerExecutor()
    private val scheduler = ManualTimerExecutor()
    private val port = QueuedPort()
    private val platform = FakeRoutePlatform(fixturePair())
    private val config = PcmTransportConfiguration.parse(transportValues(transportCaseRows().getValue("tight")), 10_000)
    private val routing = validRoutingConfiguration()
    private val commandRecorders = CopyOnWriteArrayList<FakeRecorder>()
    private val commandSubmits = CopyOnWriteArrayList<(ShortArray, Long) -> Boolean>()
    private val fallbackRecorders = CopyOnWriteArrayList<FakeRecorder>()
    private val fallbackSubmits = CopyOnWriteArrayList<(ShortArray, Long) -> Boolean>()
    private val wakeRecorders = CopyOnWriteArrayList<FakeRecorder>()
    private val wakeSubmits = CopyOnWriteArrayList<(ShortArray, Long) -> Boolean>()
    private var onDevice: () -> Unit = {}
    private var onMode: () -> Unit = {}
    private var sessionOpening: CommandRouteOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
    /** Production opens the session at its first use (a command or a wake start); false: the test opens it itself. */
    private var openOnFirstUse = false
    private var sessionOpened = false
    private val replies = CopyOnWriteArrayList<PcmOpenReply>()
    private val forwarded = CopyOnWriteArrayList<CommandRouteEffect>()

    private val transport: CommandPcmTransport = CommandPcmTransport(
        config, port, scheduler, microphoneReleaseWaitMs = 500, routeSession = {
            if (openOnFirstUse && !sessionOpened) {
                sessionOpened = true
                session.open()
            }
            sessionOpening
        },
        builtInRecorderFactory = { submit, _ ->
            FakeRecorder().also { wakeRecorders += it; wakeSubmits += submit }
        },
        routeEffects = { forwarded += it },
    )

    private val session = CommandRouteSession(
        routing, platform,
        listeners = { _, device, mode -> onDevice = device; onMode = mode; AutoCloseable { } },
        executor = executor,
        commandRecorderFactory = { _, submit, _ -> FakeRecorder().also { commandRecorders += it; commandSubmits += submit } },
        fallbackRecorderFactory = { submit, _ -> FakeRecorder().also { fallbackRecorders += it; fallbackSubmits += submit } },
        frames = transport,
        effects = transport::onEffect,
    )

    init {
        sessionOpening = CommandRouteOpening.Opened(session)
    }

    @After
    fun shutdown() {
        executor.shutdownNow()
        scheduler.shutdownNow()
    }

    private fun drainRoute() {
        executor.submit {}.get(2, TimeUnit.SECONDS)
    }

    private fun await(what: String, condition: () -> Boolean) {
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
        while (!condition() && System.nanoTime() < limit) Thread.sleep(5)
        assertTrue(what, condition())
    }

    private fun frame(value: Int, samples: Int = FRAME) = ShortArray(samples) { value.toShort() }

    /** A command capture open on the route session, up to and including the Connected state. */
    private fun connectedCommand(): Long {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("started reply") { replies.isNotEmpty() }
        val started = replies.last() as PcmOpenReply.Started
        await("recorder") { commandRecorders.isNotEmpty() }
        platform.device = CommunicationDeviceRead.SCO
        await("connected") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }
        return started.generation
    }

    private fun ack(batch: Map<String, Any?>) = transport.acknowledge(
        if (batch["purpose"] == "wake") PcmCapturePurpose.WAKE else PcmCapturePurpose.COMMAND,
        batch["generation"] as Long, batch["sequence"] as Long,
    )

    @Test
    fun frames_are_kept_from_connected_on_and_the_utterance_cap_ends_the_capture_after_its_last_batch() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("started reply") { replies.isNotEmpty() }
        val started = replies.single() as PcmOpenReply.Started
        assertEquals(PcmCapturePurpose.COMMAND, started.purpose)
        assertEquals(CommandPcmTransport.ROUTE_SCO, started.route)
        assertFalse(started.phoneFallback)
        await("recorder") { commandRecorders.isNotEmpty() }
        val submit = commandSubmits.single()

        // Requested and verified, but no connect edge yet: nothing is kept or charged.
        submit(frame(7), 0L)
        await("verified") { drainRoute(); session.state == CommandRouteState.REQUESTED }
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())

        platform.device = CommunicationDeviceRead.SCO
        await("connected") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }
        // Three 512-sample frames: one full 1280-sample batch and 256 samples of the next.
        submit(frame(1), 100_000L)
        submit(frame(2), 132_000L)
        submit(frame(3), 164_000L)
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())

        executor.fire(routing.commandUtteranceMaxMs)
        drainRoute()
        await("reader stopped at the cap") { commandRecorders.single().stopped }
        port.drain()

        val batches = port.batches()
        assertEquals(listOf(0L, 1L), batches.map { it["sequence"] })
        assertEquals(listOf(1280, 256), batches.map { it["samples"] })
        assertEquals(100_000L, batches[0]["captureStartUs"])
        // The second batch starts 1280 samples (80 ms) after the first.
        assertEquals(180_000L, batches[1]["captureStartUs"])
        assertEquals("end", port.messages.last()["type"])
        assertEquals("captured", port.messages.last()["reason"])
        // Frames after the cap are not kept.
        assertTrue(submit(frame(9), 300_000L))
        port.drain()
        assertEquals(2, port.batches().size)
    }

    @Test
    fun split_frame_bytes_reach_dart_in_capture_order_with_actual_route_metadata() {
        val generation = connectedCommand()
        val submit = commandSubmits.single()
        // Distinct values prove order: samples 0..1279 of the stream land in batch 0.
        submit(ShortArray(FRAME) { it.toShort() }, 0L)
        submit(ShortArray(FRAME) { (FRAME + it).toShort() }, 32_000L)
        submit(ShortArray(FRAME) { (2 * FRAME + it).toShort() }, 64_000L)
        port.drain()
        val first = port.batches().single()
        assertEquals(1, first["schemaVersion"])
        assertEquals("command", first["purpose"])
        assertEquals(generation, first["generation"])
        assertEquals(0L, first["sequence"])
        assertEquals("bluetooth_sco", first["route"])
        assertEquals(false, first["phoneFallback"])
        assertEquals(true, first["inputVerified"])
        val pcm = first["pcm"] as ByteArray
        assertEquals(1280 * 2, pcm.size)
        for (index in listOf(0, 511, 512, 1279)) {
            val sample = (pcm[index * 2].toInt() and 0xff) or (pcm[index * 2 + 1].toInt() shl 8)
            assertEquals(index, sample)
        }
    }

    @Test
    fun a_delayed_consumer_keeps_credits_until_acknowledged_and_exhaustion_is_a_typed_discontinuity() {
        connectedCommand()
        val submit = commandSubmits.single()
        // Five frames fill both credits (2 * 1280 = 2560 samples) and nothing is acknowledged.
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        port.drain()
        assertEquals(2, port.batches().size)
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())

        // The sixth frame needs a third credit that does not exist.
        submit(frame(6), 160_000L)
        port.drain()
        val discontinuity = port.events("discontinuity").single()
        assertEquals("no_credit", discontinuity["reason"])
        await("capture stopped") { commandRecorders.single().stopped }
        // The delivered batches still occupy the budget: the consumer has not acknowledged them.
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())
        assertTrue(ack(port.batches()[0]))
        assertTrue(ack(port.batches()[1]))
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    @Test
    fun acknowledging_one_batch_returns_exactly_its_credit_and_duplicates_mint_nothing() {
        connectedCommand()
        val submit = commandSubmits.single()
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        port.drain()
        val (first, second) = port.batches()
        assertTrue(ack(first))
        assertFalse(ack(first))
        assertFalse(transport.acknowledge(PcmCapturePurpose.COMMAND, first["generation"] as Long, 99L))
        assertFalse(transport.acknowledge(PcmCapturePurpose.WAKE, second["generation"] as Long, second["sequence"] as Long))
        assertFalse(transport.acknowledge(PcmCapturePurpose.COMMAND, 12345L, 0L))
        assertEquals(PcmCreditOccupancy(1, config.batchChargeBytes), transport.occupancy())
        // Only the returned credit admits a new batch; the duplicate did not add a second one.
        submit(frame(7), 160_000L)
        submit(frame(8), 192_000L)
        submit(frame(9), 224_000L)
        port.drain()
        assertEquals(1, port.events("discontinuity").size)
    }

    @Test
    fun cancel_fences_pending_delivery_and_releases_microphone_and_route_without_waiting_for_dart() {
        connectedCommand()
        val submit = commandSubmits.single()
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        // The ready cue (the first non-zero verified frame after Connected) is raised on the route
        // executor: wait for it to settle.
        drainRoute()
        // The delivery thread has not run: both batches and the ready cue are still queued for it.
        assertEquals(3, port.pending())
        val released = CompletableFuture<Boolean>()
        transport.cancel(1L) { released.complete(it) }

        assertTrue(released.get(3, TimeUnit.SECONDS))
        assertTrue(commandRecorders.single().stopped)
        await("route request cleared") { drainRoute(); platform.clears == 1 }
        // The queued batches have not been drained, so they still occupy the budget.
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())
        port.drain()
        // Draining the fenced deliveries settled them; neither the batches nor the queued ready cue reached
        // Dart and nothing was acknowledged.
        assertTrue(port.messages.isEmpty())
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
        // Frames of the cancelled capture are dropped.
        assertTrue(submit(frame(1), 0L))
        port.drain()
        assertTrue(port.messages.isEmpty())
    }

    /** Command teardown completes with the route release, and the lease sink hears exactly that. */
    @Test
    fun a_cancelled_command_settles_its_tag_only_at_the_release_edge_not_at_the_clear_call() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("started reply") { replies.isNotEmpty() }
        await("recorder") { commandRecorders.isNotEmpty() }
        platform.device = CommunicationDeviceRead.SCO
        await("connected") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }

        transport.cancel(1L) { }
        await("clear call issued") { drainRoute(); platform.clears == 1 }
        // Clearing is not release: the tag is still unsettled.
        assertTrue(forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().isEmpty())

        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        await("settled at the release edge") {
            drainRoute()
            forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().any { it.captureGeneration == TAG && it.released }
        }
        assertEquals(1, forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().size)
    }

    /** The one queued start. A tap accepted after the busy span waits for the release edge, then acquires. */
    @Test
    fun a_tap_after_the_command_finished_while_the_route_releases_waits_for_the_release_edge_and_then_acquires() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("started reply") { replies.isNotEmpty() }
        await("recorder") { commandRecorders.isNotEmpty() }
        platform.device = CommunicationDeviceRead.SCO
        await("connected") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }
        transport.cancel(1L) { }
        await("clear call issued") { drainRoute(); platform.clears == 1 }
        session.commandFinished()

        replies.clear()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG + 1) { replies += it }
        drainRoute()
        assertTrue("the queued start waits", replies.isEmpty())
        assertEquals(1, platform.requests)

        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        await("the queued start acquired after the release edge") { drainRoute(); replies.isNotEmpty() }
        assertTrue(replies.single() is PcmOpenReply.Started)
        assertEquals(2, platform.requests)
        val settledTags = forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().map { it.captureGeneration }
        assertEquals(listOf(TAG), settledTags)
    }

    /** The release deadline expires first, so the queued start ends unavailable and requests nothing. */
    @Test
    fun a_queued_start_ends_unavailable_when_the_release_deadline_expires_first() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("started reply") { replies.isNotEmpty() }
        await("recorder") { commandRecorders.isNotEmpty() }
        platform.device = CommunicationDeviceRead.SCO
        await("connected") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }
        transport.cancel(1L) { }
        await("clear call issued") { drainRoute(); platform.clears == 1 }
        session.commandFinished()
        replies.clear()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG + 1) { replies += it }
        drainRoute()

        executor.fire(routing.routeReleaseDeadlineMs)
        await("the queued start ended") { drainRoute(); replies.isNotEmpty() }
        assertEquals(PcmOpenReply.Unavailable("release_unconfirmed"), replies.single())
        assertEquals(1, platform.requests)
        assertEquals(
            listOf(false),
            forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().map { it.released },
        )
        assertEquals(
            listOf(TAG + 1),
            forwarded.filterIsInstance<CommandRouteEffect.RouteNotAcquired>().map { it.captureGeneration },
        )
    }

    @Test
    fun cancel_with_batches_already_delivered_keeps_them_charged_until_dart_acknowledges() {
        connectedCommand()
        val submit = commandSubmits.single()
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        port.drain()
        val delivered = port.batches()
        transport.cancel(1L) { }
        await("microphone released") { commandRecorders.single().stopped }
        await("route request cleared") { drainRoute(); platform.clears == 1 }
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())
        assertTrue(ack(delivered[1]))
        assertEquals(PcmCreditOccupancy(1, config.batchChargeBytes), transport.occupancy())
        assertFalse(ack(delivered[1]))
        assertTrue(ack(delivered[0]))
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    @Test
    fun a_retired_capture_occupies_the_shared_budget_while_the_next_capture_starts() {
        connectedCommand()
        val submit = commandSubmits.single()
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        port.drain()
        val retired = port.batches()
        transport.cancel(1L) { }
        await("route request cleared") { drainRoute(); platform.clears == 1 }

        // A wake capture on the built-in microphone starts while Dart still holds the old batches.
        val wakeReply = CompletableFuture<PcmOpenReply>()
        sessionOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { wakeReply.complete(it) }
        val started = wakeReply.get(3, TimeUnit.SECONDS) as PcmOpenReply.Started
        assertEquals(PcmCapturePurpose.WAKE, started.purpose)
        assertEquals(2L, started.generation)
        assertEquals(CommandPcmTransport.ROUTE_BUILT_IN, started.route)
        wakeSubmits.single()(frame(5), 0L)
        wakeSubmits.single()(frame(5), 32_000L)
        wakeSubmits.single()(frame(5), 64_000L)
        port.drain()
        // The retired generation still holds both credits, so the live one has none: typed discontinuity.
        assertEquals("no_credit", port.events("discontinuity").single()["reason"])
        assertTrue(ack(retired[0]))
        assertTrue(ack(retired[1]))
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    @Test
    fun wake_frames_never_enter_a_command_capture_after_the_purpose_changes() {
        sessionOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
        val wakeReply = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { wakeReply.complete(it) }
        val wake = wakeReply.get(3, TimeUnit.SECONDS) as PcmOpenReply.Started
        val staleWakeSubmit = wakeSubmits.single()
        val wakeReleased = CompletableFuture<Boolean>()
        transport.cancel(wake.generation) { wakeReleased.complete(it) }
        assertTrue(wakeReleased.get(3, TimeUnit.SECONDS))
        assertTrue(wakeRecorders.single().stopped)

        sessionOpening = CommandRouteOpening.Opened(session)
        val command = connectedCommand()
        assertEquals(wake.generation + 1, command)
        // The retired wake recorder still delivers a late frame: it is dropped, not charged to the command.
        staleWakeSubmit(frame(9), 0L)
        commandSubmits.single()(frame(1), 0L)
        port.drain()
        assertEquals(PcmCreditOccupancy(1, config.batchChargeBytes), transport.occupancy())
        commandSubmits.single()(frame(1), 32_000L)
        commandSubmits.single()(frame(1), 64_000L)
        port.drain()
        val pcm = port.batches().single()["pcm"] as ByteArray
        val samples = (0 until pcm.size / 2).map { (pcm[it * 2].toInt() and 0xff) or (pcm[it * 2 + 1].toInt() shl 8) }
        assertTrue(samples.all { it == 1 })
        assertEquals("command", port.batches().single()["purpose"])
    }

    @Test
    fun rapid_restart_keeps_late_frames_and_acknowledgements_of_the_old_capture_apart_from_the_new_one() {
        val first = connectedCommand()
        val oldSubmit = commandSubmits.single()
        repeat(3) { oldSubmit(frame(1), it * 32_000L) }
        port.drain()
        val oldBatch = port.batches().single()
        val released = CompletableFuture<Boolean>()
        transport.cancel(first) { released.complete(it) }
        assertTrue(released.get(3, TimeUnit.SECONDS))
        // The route is released by the edge, then an immediate restart starts a fresh generation.
        await("clear issued") { drainRoute(); platform.clears == 1 }
        platform.device = CommunicationDeviceRead.NOT_SCO
        await("released") { onDevice(); drainRoute(); session.state == CommandRouteState.RELEASED }
        session.commandFinished()
        replies.clear()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("second started reply") { replies.isNotEmpty() }
        val second = (replies.single() as PcmOpenReply.Started).generation
        assertEquals(first + 1, second)
        await("second recorder") { commandRecorders.size == 2 }
        platform.device = CommunicationDeviceRead.SCO
        await("connected again") { onDevice(); drainRoute(); session.state == CommandRouteState.CONNECTED }

        // A late frame of the first recorder is fenced by the session; the old batch's own ack settles its own slot.
        assertTrue(oldSubmit(frame(4), 500_000L))
        commandSubmits[1](frame(2), 600_000L)
        assertEquals(PcmCreditOccupancy(2, 2 * config.batchChargeBytes), transport.occupancy())
        assertTrue(ack(oldBatch))
        assertFalse(ack(oldBatch))
        assertEquals(PcmCreditOccupancy(1, config.batchChargeBytes), transport.occupancy())
        port.drain()
        // Only the first capture's batch was ever delivered; the second holds a partial batch.
        assertEquals(listOf(first), port.batches().map { it["generation"] })
    }

    @Test
    fun a_labelled_phone_fallback_is_a_new_capture_with_actual_built_in_route_metadata() {
        connectedCommand()
        val headsetSubmit = commandSubmits.single()
        headsetSubmit(frame(1), 0L)
        // Loss: the SCO link drops and the utterance is discarded.
        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        drainRoute()
        await("route lost") { port.drain(); port.events("discontinuity").isNotEmpty() }
        assertEquals("route_lost", port.events("discontinuity").single()["reason"])
        await("reader released") { commandRecorders.single().stopped }
        await("clear") { drainRoute(); platform.clears == 1 }
        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        session.commandFinished()
        await("fallback recorder") { onDevice(); drainRoute(); fallbackRecorders.isNotEmpty() }
        await("capture offered") { port.drain(); port.events("captureOpened").isNotEmpty() }
        val opened = port.events("captureOpened").single()
        assertEquals("built_in", opened["route"])
        assertEquals(true, opened["phoneFallback"])
        assertEquals(2L, opened["generation"])

        repeat(3) { fallbackSubmits.single()(frame(3), it * 32_000L) }
        port.drain()
        val batch = port.batches().last()
        assertEquals("built_in", batch["route"])
        assertEquals(true, batch["phoneFallback"])
        assertEquals(2L, batch["generation"])
    }

    @Test
    fun an_unavailable_route_session_opens_nothing() {
        sessionOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        assertEquals(PcmOpenReply.NotInUse("rollout_disabled"), replies.single())
        assertTrue(commandRecorders.isEmpty())
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    @Test
    fun without_a_unique_headset_pair_the_open_reports_the_built_in_path_and_holds_no_capture() {
        platform.pair = null
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("answer") { replies.isNotEmpty() }
        assertEquals(PcmOpenReply.BuiltInPath, replies.single())
        assertTrue(commandRecorders.isEmpty())
        assertEquals(0, platform.requests)
        // Nothing stays active: the next open is accepted once the controller's busy span ends.
        session.commandFinished()
        replies.clear()
        platform.pair = fixturePair()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("second answer") { replies.isNotEmpty() }
        assertTrue(replies.single() is PcmOpenReply.Started)
    }

    @Test
    fun a_detached_listener_drains_every_outstanding_reservation_and_stops_the_capture() {
        connectedCommand()
        val submit = commandSubmits.single()
        repeat(5) { submit(frame(it + 1), it * 32_000L) }
        port.drain()
        assertEquals(2, transport.occupancy().credits)
        port.attached = false
        port.epoch++
        transport.listenerDetached()
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
        await("capture stopped") { commandRecorders.single().stopped }
        assertNull(port.events("end").firstOrNull())
    }

    @Test
    fun a_second_open_while_a_capture_is_active_is_refused_without_a_second_microphone_owner() {
        sessionOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
        val first = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { first.complete(it) }
        first.get(3, TimeUnit.SECONDS)
        val second = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { second.complete(it) }
        assertEquals(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_CAPTURE_BUSY), second.get(3, TimeUnit.SECONDS))
        assertEquals(1, wakeRecorders.size)
    }

    @Test
    fun a_command_start_the_lifecycle_dropped_is_answered_and_releases_the_capture_slot() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        await("first reply") { replies.isNotEmpty() }
        // The controller's busy span is still open, so the lifecycle drops the next start without any effect.
        transport.cancel((replies.single() as PcmOpenReply.Started).generation) { }
        replies.clear()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { replies += it }
        drainRoute()
        assertTrue(replies.isEmpty())
        scheduler.fire(OPEN_REPLY_TIMEOUT_MS)
        await("timeout reply") { replies.isNotEmpty() }
        assertEquals(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_NO_RESPONSE), replies.single())
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
        // The capture slot is free again.
        sessionOpening = CommandRouteOpening.NotOpened(CommandRouteUnavailability.ROLLOUT_DISABLED)
        val wake = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { wake.complete(it) }
        assertTrue(wake.get(3, TimeUnit.SECONDS) is PcmOpenReply.Started)
    }

    @Test
    fun a_tagged_start_the_lifecycle_dropped_is_answered_at_once_and_every_effect_reaches_the_lease_sink() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("first reply") { replies.isNotEmpty() }
        transport.cancel((replies.single() as PcmOpenReply.Started).generation) { }
        replies.clear()
        // The controller's busy span is still open: the tagged start is dropped.
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG + 1) { replies += it }
        await("answered without the timeout") { replies.isNotEmpty() }
        assertEquals(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_ROUTE_NOT_ACQUIRED), replies.single())
        assertEquals(
            listOf(TAG + 1),
            forwarded.filterIsInstance<CommandRouteEffect.RouteNotAcquired>().map { it.captureGeneration },
        )
        // The first, tagged start acquired the route and its settlement carries the same tag.
        await("settlement forwarded") {
            drainRoute()
            forwarded.filterIsInstance<CommandRouteEffect.RouteSettled>().any { it.captureGeneration == TAG } ||
                forwarded.any { it is CommandRouteEffect.StartCommandRecorder }
        }
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    @Test
    fun a_cancel_the_route_executor_handles_after_the_next_open_never_ends_the_next_capture() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("first reply") { replies.isNotEmpty() }
        val generation = (replies.single() as PcmOpenReply.Started).generation
        // Hold the route executor: the lifecycle cancel of the first capture runs after the second open.
        val release = java.util.concurrent.CountDownLatch(1)
        executor.execute { release.await() }
        try {
            transport.cancel(generation) { }
            replies.clear()
            // The controller's busy span is still open: the tagged start is dropped.
            transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG + 1) { replies += it }
        } finally {
            release.countDown()
        }
        await("answered without the timeout") { drainRoute(); replies.isNotEmpty() }
        drainRoute()
        assertEquals(listOf<PcmOpenReply>(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_ROUTE_NOT_ACQUIRED)), replies.toList())
        assertEquals(
            listOf(TAG + 1),
            forwarded.filterIsInstance<CommandRouteEffect.RouteNotAcquired>().map { it.captureGeneration },
        )
    }

    @Test
    fun a_tagged_command_open_refused_because_a_capture_is_active_reports_that_it_holds_no_route() {
        session.open()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG) { replies += it }
        await("first reply") { replies.isNotEmpty() }
        replies.clear()
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, TAG + 1) { replies += it }
        await("busy reply") { replies.isNotEmpty() }
        assertEquals(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_CAPTURE_BUSY), replies.single())
        assertEquals(
            listOf(TAG + 1),
            forwarded.filterIsInstance<CommandRouteEffect.RouteNotAcquired>().map { it.captureGeneration },
        )
        // An untagged open that is refused reports nothing to settle.
        transport.open(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT) { }
        assertEquals(1, forwarded.filterIsInstance<CommandRouteEffect.RouteNotAcquired>().size)
    }

    @Test
    fun a_command_reader_that_stops_by_itself_is_a_native_failure_that_names_its_check() {
        connectedCommand()
        val recorder = commandRecorders.single()

        recorder.stopReason = RecorderStopReason.TIMESTAMP_INVALID
        recorder.stopMetrics = "reads=5 rej_behind_read=1 ahead=-1536"
        recorder.readerExitedAndReleased.complete(Unit)

        await("discontinuity event") { drainRoute(); port.drain(); port.events("discontinuity").isNotEmpty() }
        val discontinuity = port.events("discontinuity").single()
        assertEquals("native_failure", discontinuity["reason"])
        assertEquals("timestamp_invalid", discontinuity["detail"])
        assertEquals("reads=5 rej_behind_read=1 ahead=-1536", discontinuity["metrics"])
    }

    @Test
    fun a_command_reader_that_stops_without_a_named_check_sends_no_detail() {
        connectedCommand()

        commandRecorders.single().readerExitedAndReleased.complete(Unit)

        await("discontinuity event") { drainRoute(); port.drain(); port.events("discontinuity").isNotEmpty() }
        val discontinuity = port.events("discontinuity").single()
        assertEquals("native_failure", discontinuity["reason"])
        assertFalse(discontinuity.containsKey("detail"))
        assertFalse(discontinuity.containsKey("metrics"))
    }

    @Test
    fun a_call_during_a_command_ends_it_as_cancelled_and_names_the_audio_mode_reason() {
        connectedCommand()
        platform.mode = AudioModeRead.NOT_NORMAL
        onMode()
        await("end event") { drainRoute(); port.drain(); port.events("end").isNotEmpty() }
        val end = port.events("end").single()
        assertEquals("cancelled", end["reason"])
        assertEquals("audio_mode", end["unavailableReason"])
    }

    @Test
    fun a_command_start_preempts_a_wake_capture_with_a_typed_discontinuity_and_then_owns_the_microphone() {
        session.open()
        session.setWakeEnabled(true)
        drainRoute()
        val wake = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { wake.complete(it) }
        assertTrue(wake.get(3, TimeUnit.SECONDS) is PcmOpenReply.Started)
        wakeSubmits.single()(frame(3), 0L)

        session.start(CommandStartTrigger.EXPLICIT)
        await("wake stopped for the command") { wakeRecorders.single().stopped }
        await("command recorder started after the wake reader released") { drainRoute(); commandRecorders.isNotEmpty() }
        port.drain()
        assertEquals("preempted", port.events("discontinuity").single()["reason"])
        assertEquals("wake", port.events("discontinuity").single()["purpose"])
        // The wake capture's partial batch was dropped, so it holds no credit.
        assertEquals(PcmCreditOccupancy(0, 0), transport.occupancy())
    }

    private class WakeHandle : OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = CompletableFuture<Unit>()
        override val inputKindVerification = InputKindVerification.VERIFIED
        override fun start() = true
        override fun stop() { readerExitedAndReleased.complete(Unit) }
    }

    private class StartResult : MethodChannel.Result {
        val errors = mutableListOf<String>()
        var successes = 0
        override fun success(result: Any?) { successes++ }
        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) { errors += errorCode }
        override fun notImplemented() = Unit
    }

    /**
     * After a cold or service restart, the wake channel's gate is the route
     * session, and the session must exist when wake starts, not only after the first command. A wake start with no
     * earlier command meets another app's SCO hold: refused, the hold reported to Dart, and the clear edge offers the
     * re-arm, which then starts on a verified built-in recorder.
     */
    @Test
    fun a_wake_start_with_no_earlier_command_meets_a_foreign_hold_and_rearms_at_the_clear_edge() {
        openOnFirstUse = true
        platform.device = CommunicationDeviceRead.SCO
        val wakeReaders = CopyOnWriteArrayList<WakeHandle>()
        val runtime = wakeRuntime(wakeReaders)
        val request = mapOf("dartClockUs" to 1L, "captureMode" to "native")

        val refused = StartResult()
        runtime.startCapture(request, refused)
        assertEquals(listOf(OpenWakeWordError.WAKE_NOT_ADMITTED), refused.errors)
        assertTrue(wakeReaders.isEmpty())
        drainRoute()
        assertTrue(forwarded.contains(CommandRouteEffect.ForeignHolderChanged(held = true)))

        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        drainRoute()
        assertTrue(forwarded.contains(CommandRouteEffect.ForeignHolderChanged(held = false)))
        assertEquals(1, forwarded.count { it is CommandRouteEffect.WakeRearmAllowed })
        assertTrue(forwarded.contains(CommandRouteEffect.WakeRearmAllowed(verifiedBuiltInRequired = true)))

        val rearmed = StartResult()
        runtime.startCapture(request, rearmed)
        assertEquals(1, rearmed.successes)
        assertEquals(1, wakeReaders.size)
        runtime.stopCapture(StartResult())
    }

    private fun wakeRuntime(wakeReaders: MutableList<WakeHandle>) = OpenWakeWordChannelRuntime(
        ContextWrapper(null),
        captureDeadlinesOverride = captureTestDeadlines(),
        platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
        workerPost = { it.run(); true },
        initiallyInitialized = true,
        nativeCaptureFactoryOverride = { _, _, _, _, _ -> WakeHandle().also { wakeReaders += it } },
        callerProvider = { CaptureChannelCaller.PRODUCTION_SERVICE },
        routeWakeGate = { transport.wakeGate() },
    )

    /**
     * The first wake start of the process opens the route session and must read its first snapshot before it asks
     * for admission. The session's executor is held here, so the open completes only when the test lets it. Without
     * the wait the start reads the initial refusal: one refused start and one Dart failure count per cold start.
     */
    @Test
    fun the_first_wake_start_waits_for_the_session_snapshot_and_is_admitted_on_its_first_try() {
        openOnFirstUse = true
        platform.device = CommunicationDeviceRead.NOT_SCO
        val held = java.util.concurrent.CountDownLatch(1)
        executor.execute { held.await() }
        val wakeReaders = CopyOnWriteArrayList<WakeHandle>()
        val runtime = wakeRuntime(wakeReaders)
        val request = mapOf("dartClockUs" to 1L, "captureMode" to "native")
        val start = StartResult()
        val starter = Thread { runtime.startCapture(request, start) }.apply { isDaemon = true; start() }

        await("the wake start waits for the snapshot") {
            starter.state == Thread.State.TIMED_WAITING || !starter.isAlive
        }
        assertTrue("the start answered before the session read its first snapshot", starter.isAlive)
        held.countDown()
        starter.join(3_000)

        assertTrue(start.errors.toString(), start.errors.isEmpty())
        assertEquals(1, start.successes)
        assertEquals(1, wakeReaders.size)
        drainRoute()
        assertFalse(forwarded.any { it is CommandRouteEffect.ForeignHolderChanged })
        runtime.stopCapture(StartResult())
    }

    /**
     * A refused wake open on the transport's own wake purpose tells the route session that wake is wanted, as the
     * wake channel's refused start does: the clear edge of the foreign hold then offers the re-arm.
     */
    @Test
    fun a_wake_open_the_gate_refuses_marks_wake_wanted_so_the_clear_edge_offers_the_rearm() {
        platform.device = CommunicationDeviceRead.SCO
        session.open()
        drainRoute()
        val reply = CompletableFuture<PcmOpenReply>()
        transport.open(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC) { reply.complete(it) }
        assertEquals(PcmOpenReply.Unavailable(CommandPcmTransport.REASON_ROUTE_NOT_RELEASED), reply.get(3, TimeUnit.SECONDS))
        drainRoute()
        assertTrue(wakeRecorders.isEmpty())

        platform.device = CommunicationDeviceRead.NOT_SCO
        onDevice()
        drainRoute()
        assertEquals(listOf(CommandRouteEffect.WakeRearmAllowed(verifiedBuiltInRequired = true)),
            forwarded.filterIsInstance<CommandRouteEffect.WakeRearmAllowed>())
    }

    private companion object {
        const val OPEN_REPLY_TIMEOUT_MS = 5_000L
        const val TAG = 41L
        const val FRAME = 512
        const val HELD_HOURS = 1L
    }
}
