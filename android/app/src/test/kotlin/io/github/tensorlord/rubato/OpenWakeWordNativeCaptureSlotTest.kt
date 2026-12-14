package io.github.tensorlord.rubato

import android.content.ContextWrapper
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import android.media.AudioTimestamp
import io.flutter.plugin.common.MethodChannel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OpenWakeWordNativeCaptureSlotTest {
    @Test
    fun reader_exit_barrier_waits_for_release_and_only_completes_once() {
        var deadline: (() -> Unit)? = null
        val reader = java.util.concurrent.CompletableFuture<Unit>()
        val results = mutableListOf<Boolean>()
        NativeReaderExitBarrier { _, callback -> deadline = callback }.await(reader, 1000) { results.add(it) }
        assertTrue(results.isEmpty())
        reader.complete(Unit)
        assertEquals(listOf(true), results)
        deadline!!()
        assertEquals(listOf(true), results)
    }

    @Test
    fun reader_exit_deadline_and_exception_are_not_release_receipts() {
        var deadline: (() -> Unit)? = null
        val reader = java.util.concurrent.CompletableFuture<Unit>()
        val results = mutableListOf<Boolean>()
        NativeReaderExitBarrier { _, callback -> deadline = callback }.await(reader, 1000) { results.add(it) }
        deadline!!()
        reader.complete(Unit)
        assertEquals(listOf(false), results)
        val failed = java.util.concurrent.CompletableFuture<Unit>()
        val errors = mutableListOf<Boolean>()
        NativeReaderExitBarrier { _, _ -> }.await(failed, 1000) { errors.add(it) }
        failed.completeExceptionally(IllegalStateException("release failed"))
        assertEquals(listOf(false), errors)
    }

    @Test
    fun hardware_timestamp_accounts_for_buffered_frames_after_delayed_admission() {
        // The owner holds the first frame while AudioRecord has already
        // captured 1,024 more frames. The timestamp names frame 1,536, while
        // this read returned frame 512; the returned frame therefore began at
        // 32 ms, not at the later read/submit time.
        val timestamp = AudioTimestamp().apply {
            framePosition = 1_536L
            nanoTime = 96_000_000L
        }

        assertEquals(
            32_000L,
            OpenWakeWordAudioTimestampOrigin.validatedFirstFrameUs(
                timestamp,
                512L,
                16_000,
                0L,
                96_000_000L,
            ),
        )
    }

    @Test
    fun invalid_timestamp_metadata_never_gets_a_late_clock_fallback() {
        val retrograde = AudioTimestamp().apply {
            framePosition = 1_000L
            nanoTime = 90_000_000L
        }
        val future = AudioTimestamp().apply {
            framePosition = 1_536L
            nanoTime = 97_000_000L
        }
        val reset = AudioTimestamp().apply {
            framePosition = -1L
            nanoTime = 90_000_000L
        }
        val overflow = AudioTimestamp().apply {
            framePosition = Long.MAX_VALUE
            nanoTime = 90_000_000L
        }

        assertInvalid { OpenWakeWordAudioTimestampOrigin.validatedFirstFrameUs(retrograde, 512L, 16_000, 0L, 96_000_000L, 2_000L) }
        assertInvalid { OpenWakeWordAudioTimestampOrigin.validatedFirstFrameUs(future, 512L, 16_000, 0L, 96_000_000L) }
        assertInvalid { OpenWakeWordAudioTimestampOrigin.validatedFirstFrameUs(reset, 0L, 16_000, 0L, 96_000_000L) }
        assertInvalid { OpenWakeWordAudioTimestampOrigin.validatedFirstFrameUs(overflow, 0L, 16_000, 0L, 96_000_000L) }
    }

    @Test
    fun delayed_owner_release_keeps_one_frame_and_fifo_timestamp() {
        val slot = OpenWakeWordNativeCaptureSlot()
        val first = NativeCaptureFrame(1L, 1_000L, ShortArray(512) { 1 })
        val second = NativeCaptureFrame(1L, 33_000L, ShortArray(512) { 2 })
        val waiterDone = CountDownLatch(1)
        val waiterEntered = CountDownLatch(1)
        var waiterAvailable = false

        assertTrue(slot.offer(first))
        assertEquals(0L, slot.waitingEvents())
        val waiter = Thread {
            // awaitAvailable calls isActive while holding the slot's monitor, before it counts the wait and
            // waits. waitingEvents() below needs the same monitor, so it can only run once the waiter is waiting.
            waiterAvailable = slot.awaitAvailable {
                waiterEntered.countDown()
                true
            }
            waiterDone.countDown()
        }
        waiter.start()
        assertTrue(waiterEntered.await(5, TimeUnit.SECONDS))
        assertEquals(1L, slot.waitingEvents())
        assertEquals("the waiter stays blocked while the owner holds the frame", 1L, waiterDone.count)
        assertFalse(slot.offer(second))

        val firstLease = slot.take()!!
        assertEquals(1_000L, firstLease.frame.captureStartUs)
        slot.release(firstLease.token)
        assertTrue(waiterDone.await(1, TimeUnit.SECONDS))
        assertTrue(waiterAvailable)
        assertTrue(slot.offer(second))
        val secondLease = slot.take()!!
        assertEquals(33_000L, secondLease.frame.captureStartUs)
        slot.release(secondLease.token)
        assertNull(slot.take())
        joinStopped(waiter, "waiter")
        slot.clearWaitingEvents()
        assertEquals(0L, slot.waitingEvents())
    }

    @Test
    fun clear_cancels_waiter_without_leaving_a_post_reset_frame() {
        val slot = OpenWakeWordNativeCaptureSlot()
        assertTrue(slot.offer(NativeCaptureFrame(1L, 1_000L, ShortArray(512))))
        val waiterDone = CountDownLatch(1)
        val waiterEntered = CountDownLatch(1)
        val active = java.util.concurrent.atomic.AtomicBoolean(true)
        var availableAfterCancel = true
        val waiter = Thread {
            availableAfterCancel = slot.awaitAvailable {
                waiterEntered.countDown()
                active.get()
            }
            waiterDone.countDown()
        }
        waiter.start()
        assertTrue(waiterEntered.await(5, TimeUnit.SECONDS))
        // The waiter holds the slot's monitor until it waits, so clear() below cannot run before that.
        assertEquals("the waiter stays blocked while the owner holds the frame", 1L, waiterDone.count)

        active.set(false)
        slot.clear()

        assertTrue(waiterDone.await(1, TimeUnit.SECONDS))
        assertFalse(availableAfterCancel)
        assertEquals(0, slot.depth())
        assertNull(slot.take())
        joinStopped(waiter, "waiter")
    }

    @Test
    fun frame_read_before_a_lifecycle_operation_is_rejected_when_submitted_afterwards() {
        eachLifecycleOperation { operation ->
            val rig = NativeRuntimeRig()
            rig.startNativeCapture()
            val readCompleted = CountDownLatch(1)
            val submitNow = CountDownLatch(1)
            val submitted = AtomicReference<Boolean?>()
            val reader = Thread {
                // AudioRecord.read() has returned; the submit callback has not run yet.
                readCompleted.countDown()
                submitNow.await(5, TimeUnit.SECONDS)
                submitted.set(rig.submit(ShortArray(512), 1_000L))
            }
            reader.isDaemon = true
            reader.start()
            assertTrue("$operation: reader did not finish its read", readCompleted.await(5, TimeUnit.SECONDS))

            val result = rig.run(operation)
            // A frame in the slot is always followed by a pump on the worker; none may be queued after this point.
            val queuedBefore = rig.queuedWorkerTasks()
            submitNow.countDown()
            joinStopped(reader, "$operation: reader")

            assertEquals("$operation: submit result", false, submitted.get())
            assertEquals("$operation: worker tasks queued by the rejected submit", queuedBefore, rig.queuedWorkerTasks())
            assertEquals("$operation: the operation must stop the live capture", 1, rig.capture.stops.get())
            rig.drainWorker()
            rig.drainMain()
            assertEquals("$operation: operation result", 1, result.successes)
            assertTrue("$operation: events reached the sink", rig.sink.events.isEmpty())
            assertEquals("$operation: detector scored a frame", 0, rig.detector.accepted.get())
        }
    }

    @Test
    fun stale_owner_release_cannot_clear_a_new_generation_lease() {
        val generation = OpenWakeWordCaptureGeneration()
        val slot = OpenWakeWordNativeCaptureSlot()
        val oldGeneration = generation.begin()
        assertTrue(slot.offer(NativeCaptureFrame(oldGeneration, 1_000L, ShortArray(512))))
        val oldLease = slot.take()!!

        generation.invalidate()
        slot.clear()
        val newGeneration = generation.begin()
        assertTrue(slot.offer(NativeCaptureFrame(newGeneration, 33_000L, ShortArray(512))))

        // This is the old pump's finally block arriving after reset and a
        // fresh capture have already reused the slot.
        slot.release(oldLease.token)
        assertEquals(1, slot.depth())
        val newLease = slot.take()!!
        assertEquals(33_000L, newLease.frame.captureStartUs)
        slot.release(newLease.token)
    }

    @Test
    fun start_activation_after_a_lifecycle_operation_cannot_own_capture() {
        eachLifecycleOperation { operation ->
            val gate = CountDownLatch(1)
            val rig = NativeRuntimeRig(startGate = gate)
            rig.attachSink()
            val start = RecordingResult()
            rig.runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), start)
            // The worker enters AudioRecord start and stays there until the gate opens.
            val worker = Thread { rig.drainWorker() }
            worker.isDaemon = true
            worker.start()
            assertTrue("$operation: start never reached the capture", rig.capture.startEntered.await(5, TimeUnit.SECONDS))

            val result = rig.run(operation)
            gate.countDown()
            joinStopped(worker, "$operation: worker")
            rig.drainWorker()
            rig.drainMain()

            assertEquals("$operation: operation result", 1, result.successes)
            assertEquals("$operation: start successes", 0, start.successes)
            assertEquals("$operation: start errors", listOf(OpenWakeWordError.CAPTURE), start.errors.map { it.code })
            assertTrue("$operation: the cancelled capture was not stopped", rig.capture.stops.get() >= 1)
            assertTrue("$operation: the microphone owner was not released", rig.capture.readerExitedAndReleased.isDone)
            assertNull("$operation: a source still owns capture", rig.ownership.current())
            assertFalse("$operation: submit accepted a frame", rig.submit(ShortArray(512), 1_000L))
            assertTrue("$operation: events reached the sink", rig.sink.events.isEmpty())
        }
    }

    @Test
    fun score_event_is_delivered_when_no_lifecycle_operation_intervenes() {
        val rig = NativeRuntimeRig()
        rig.startNativeCapture()
        assertTrue(rig.submit(ShortArray(512), 1_000L))
        rig.drainWorker()
        assertEquals(1, rig.detector.accepted.get())
        assertTrue("the event is queued for the main thread, not delivered yet", rig.sink.events.isEmpty())
        rig.drainMain()

        assertEquals(listOf("score"), rig.sink.events.map { (it as Map<*, *>)["type"] })
    }

    @Test
    fun queued_score_event_is_suppressed_when_a_lifecycle_operation_wins_before_main_delivery() {
        eachLifecycleOperation { operation ->
            val rig = NativeRuntimeRig()
            rig.startNativeCapture()
            assertTrue("$operation: frame was not accepted", rig.submit(ShortArray(512), 1_000L))
            rig.drainWorker()
            assertEquals("$operation: detector did not score the frame", 1, rig.detector.accepted.get())
            assertTrue("$operation: score event was not queued for the main thread", rig.mainQueued() > 0)

            val result = rig.run(operation)
            rig.drainMain()
            rig.drainWorker()
            rig.drainMain()

            assertEquals("$operation: operation result", 1, result.successes)
            assertTrue("$operation: events reached the sink", rig.sink.events.isEmpty())
        }
    }

    @Test
    fun terminal_capture_error_survives_its_invalidation_until_main_dispatch() {
        val generation = OpenWakeWordCaptureGeneration()
        val current = generation.begin()
        val mainQueue = java.util.concurrent.ConcurrentLinkedQueue<() -> Unit>()
        val dispatcher = OpenWakeWordPlatformDispatcher(
            isMainThread = { false },
            postToMain = { mainQueue.add(it) },
        )
        val router = OpenWakeWordEventSinkRouter(dispatcher)
        val sink = RecordingSink()
        val registration = router.replace(sink)!!

        // The producer detects a terminal read/timestamp failure, publishes
        // teardown invalidation, and only then queues the typed event.
        generation.invalidate()
        assertTrue(
            router.error(registration, "OWW_CAPTURE", "native PCM capture failed", null) {
                generation.allowsTerminalDelivery(current)
            },
        )
        assertTrue(mainQueue.isNotEmpty())
        mainQueue.remove().invoke()
        assertEquals(listOf("OWW_CAPTURE:native PCM capture failed"), sink.errors)
    }

    @Test
    fun terminal_error_from_superseded_generation_and_disposed_sink_are_suppressed() {
        val generation = OpenWakeWordCaptureGeneration()
        val old = generation.begin()
        val mainQueue = java.util.concurrent.ConcurrentLinkedQueue<() -> Unit>()
        val dispatcher = OpenWakeWordPlatformDispatcher(
            isMainThread = { false },
            postToMain = { mainQueue.add(it) },
        )
        val router = OpenWakeWordEventSinkRouter(dispatcher)
        val oldSink = RecordingSink()
        val oldRegistration = router.replace(oldSink)!!
        assertTrue(
            router.error(oldRegistration, "OWW_CAPTURE", "stale", null) {
                generation.allowsTerminalDelivery(old)
            },
        )
        generation.invalidate()
        generation.begin()
        while (mainQueue.isNotEmpty()) mainQueue.remove().invoke()
        assertTrue(oldSink.errors.isEmpty())

        val newSink = RecordingSink()
        router.replace(newSink)
        assertFalse(router.isActive(oldRegistration))
    }

    @Test
    fun source_reservation_makes_native_and_frame_fed_start_race_exclusive() {
        val ownership = OpenWakeWordCaptureSourceOwnership()
        val ready = CountDownLatch(2)
        val go = CountDownLatch(1)
        val nativeWon = java.util.concurrent.atomic.AtomicBoolean()
        val nativeToken = java.util.concurrent.atomic.AtomicReference<Long?>()
        val frameWon = java.util.concurrent.atomic.AtomicBoolean()
        val native = Thread {
            ready.countDown()
            go.await()
            val reservation = ownership.reserveNative()
            nativeToken.set(reservation?.token)
            nativeWon.set(reservation != null)
        }
        val frameFed = Thread {
            ready.countDown()
            go.await()
            frameWon.set(ownership.reserve(OpenWakeWordCaptureSource.FRAME_FED))
        }
        native.start()
        frameFed.start()
        assertTrue(ready.await(1, TimeUnit.SECONDS))
        go.countDown()
        joinStopped(native, "native starter")
        joinStopped(frameFed, "frame-fed starter")

        assertTrue(nativeWon.get() xor frameWon.get())
        val winner = if (nativeWon.get()) {
            OpenWakeWordCaptureSource.NATIVE
        } else {
            OpenWakeWordCaptureSource.FRAME_FED
        }
        assertEquals(winner, ownership.current())
        if (winner == OpenWakeWordCaptureSource.NATIVE) ownership.releaseNative(nativeToken.get()!!)
        else ownership.release(winner)
        assertNull(ownership.current())
    }

    @Test
    fun duplicate_native_start_is_idempotent_without_releasing_live_owner() {
        val ownership = OpenWakeWordCaptureSourceOwnership()
        val first = ownership.reserveNative()!!
        val duplicate = ownership.reserveNative()!!
        assertTrue(first.acquired)
        assertFalse(duplicate.acquired)
        assertEquals(first.token, duplicate.token)
        assertEquals(OpenWakeWordCaptureSource.NATIVE, ownership.current())
        ownership.releaseNative(first.token)
    }

    @Test
    fun native_start_failed_worker_post_completes_typed_method_result() {
        val result = RecordingResult()
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher(
                isMainThread = { true },
                postToMain = { it.invoke() },
            ),
            workerPost = { false },
        )

        runtime.startCapture(
            mapOf("dartClockUs" to 1L, "captureMode" to "native"),
            result,
        )

        assertEquals(1, result.errors.size)
        assertEquals("OWW_DISPOSED", result.errors.single().code)
    }

    @Test
    fun terminal_error_delivers_immediately_after_invalidation() {
        val generation = OpenWakeWordCaptureGeneration()
        val current = generation.begin()
        val sink = RecordingSink()
        val dispatcher = OpenWakeWordPlatformDispatcher(
            isMainThread = { false },
            // Production's Handler posts asynchronously; this deterministic
            // seam represents a main dispatcher that runs the queued callback
            // immediately after the producer's teardown boundary.
            postToMain = { it.invoke() },
        )
        val router = OpenWakeWordEventSinkRouter(dispatcher)
        val registration = router.replace(sink)!!

        generation.invalidate()
        router.error(registration, "OWW_CAPTURE", "timestamp unavailable", null) {
            generation.allowsTerminalDelivery(current)
        }

        assertEquals(listOf("OWW_CAPTURE:timestamp unavailable"), sink.errors)
    }

    @Test
    fun native_reader_failure_after_ordinary_stop_suppresses_terminal_error() {
        lateinit var capture: FakeAudioCapture
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher(
                isMainThread = { true },
                postToMain = { it.invoke() },
            ),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            nativeCaptureFactoryOverride = { _, _, _, _, onFailure ->
                FakeAudioCapture(onFailure).also { capture = it }
            },
        )
        val sink = RecordingSink()
        runtime.setEventSink(sink)
        val startResult = RecordingResult()
        runtime.startCapture(
            mapOf("dartClockUs" to 1L, "captureMode" to "native"),
            startResult,
        )
        assertEquals(1, startResult.successes)

        // Drive the actual runtime stop path, then deliver the callback that
        // the injected RoutedAudioRecord reader would make for a short
        // teardown read. No activation/generation/router state is manipulated
        // by the test itself.
        val stopResult = RecordingResult()
        runtime.stopCapture(stopResult)
        assertEquals(1, stopResult.successes)
        capture.failReader("AudioRecord read returned 0 bytes")
        assertTrue(sink.errors.isEmpty())
    }

    private class RecordingSink : io.flutter.plugin.common.EventChannel.EventSink {
        val errors = mutableListOf<String>()
        val events = mutableListOf<Any?>()

        override fun success(event: Any?) {
            events.add(event)
        }

        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
            errors.add("$errorCode:$errorMessage")
        }

        override fun endOfStream() = Unit
    }

    private class RecordingResult : MethodChannel.Result {
        data class Error(val code: String, val message: String?)

        val errors = mutableListOf<Error>()
        var successes = 0

        override fun success(result: Any?) {
            successes++
        }

        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
            errors.add(Error(errorCode, errorMessage))
        }

        override fun notImplemented() = Unit
    }

    private class FakeAudioCapture(
        private val onFailure: (String) -> Unit,
    ) : OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = java.util.concurrent.CompletableFuture<Unit>()
        override fun start(): Boolean = true

        override fun stop() { readerExitedAndReleased.complete(Unit) }

        fun failReader(type: String) = onFailure(type)
    }

    @Test
    fun production_activation_barrier_blocks_winning_cancel_before_audio_start() {
        data class FakeCapture(var starts: Int = 0, var stops: Int = 0)
        val generation = OpenWakeWordCaptureGeneration()
        val activation = OpenWakeWordCaptureActivation<FakeCapture>(
            generation,
            Any(),
            lifecycleBlocked = { false },
            clearSlot = {},
            stopCapture = { it.stops++ },
        )
        var created = 0
        var activated = 0
        val outcome = activation.start(
            generation.current(),
            create = {
                created++
                FakeCapture()
            },
            activate = {
                activated++
                it.starts++
                true
            },
            beforeActivate = {
                // This callback is the deterministic seam for a lifecycle
                // cancellation that wins after ownership but before the
                // AudioRecord/thread activation attempt.
                activation.invalidate()
            },
        )

        assertEquals(OpenWakeWordCaptureStartStatus.STALE, outcome.status)
        assertEquals(1, created)
        assertEquals("cancelled candidate must never start AudioRecord/thread", 0, activated)
        assertEquals(1, outcome.candidate?.stops)
    }

    @Test
    fun production_activation_barrier_handles_active_and_stale_duplicate_starts() {
        data class FakeCapture(var starts: Int = 0)
        val generation = OpenWakeWordCaptureGeneration()
        val activation = OpenWakeWordCaptureActivation<FakeCapture>(
            generation,
            Any(),
            lifecycleBlocked = { false },
            clearSlot = {},
            stopCapture = {},
        )
        var created = 0
        var activated = 0
        fun start(requested: Long) = activation.start(
            requested,
            create = {
                created++
                FakeCapture()
            },
            activate = {
                activated++
                it.starts++
                true
            },
        )

        val first = start(generation.current())
        assertEquals(OpenWakeWordCaptureStartStatus.STARTED, first.status)
        val activeEpoch = generation.current()
        val duplicate = start(activeEpoch)
        assertEquals(OpenWakeWordCaptureStartStatus.ALREADY_ACTIVE, duplicate.status)
        assertEquals(1, created)
        assertEquals(1, activated)

        activation.invalidate()
        val staleDuplicate = start(activeEpoch)
        assertEquals(OpenWakeWordCaptureStartStatus.CANCELLED, staleDuplicate.status)
        assertEquals(1, created)
        assertEquals(1, activated)
    }

    private enum class LifecycleOperation { RESET, STOP_CAPTURE, DISPOSE }

    private fun eachLifecycleOperation(row: (LifecycleOperation) -> Unit) {
        LifecycleOperation.values().forEach(row)
    }

    private fun joinStopped(thread: Thread, name: String) {
        thread.join(5_000L)
        assertFalse("$name is still alive after join", thread.isAlive)
    }

    /** A runtime whose worker and main thread are queues the test drains, with a detector that scores every frame. */
    private class NativeRuntimeRig(startGate: CountDownLatch? = null) {
        private val workerTasks = ConcurrentLinkedQueue<Runnable>()
        private val mainTasks = ConcurrentLinkedQueue<() -> Unit>()
        val ownership = OpenWakeWordCaptureSourceOwnership()
        val sink = RecordingSink()
        val detector = ScoringDetector()
        val capture = RigCapture(startGate)
        @Volatile private var submitCallback: ((ShortArray, Long) -> Boolean)? = null
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            platformDispatcher = OpenWakeWordPlatformDispatcher(
                isMainThread = { false },
                postToMain = { mainTasks.add(it) },
                monotonicUs = { 0L },
            ),
            workerPost = { workerTasks.add(it); true },
            initiallyInitialized = true,
            sourceOwnership = ownership,
            captureDeadlinesOverride = captureTestDeadlines(),
            nativeCaptureFactoryOverride = { _, _, _, submit, _ ->
                submitCallback = submit
                capture
            },
            detectorOverride = detector,
            monotonicUs = { 0L },
        )

        /** The platform reader's submit callback of the running capture. */
        fun submit(samples: ShortArray, captureStartUs: Long): Boolean =
            checkNotNull(submitCallback) { "no capture was created" }(samples, captureStartUs)

        fun attachSink() {
            runtime.setEventSink(sink)
            drainWorker()
        }

        fun startNativeCapture() {
            attachSink()
            val start = RecordingResult()
            runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), start)
            drainWorker()
            drainMain()
            assertEquals("capture start", 1, start.successes)
            // The capture-active announcement is not what the tests look for.
            sink.events.clear()
        }

        fun run(operation: LifecycleOperation): RecordingResult {
            val result = RecordingResult()
            when (operation) {
                LifecycleOperation.RESET -> runtime.reset(result)
                LifecycleOperation.STOP_CAPTURE -> runtime.stopCapture(result)
                LifecycleOperation.DISPOSE -> runtime.dispose(result)
            }
            return result
        }

        fun queuedWorkerTasks(): Int = workerTasks.size

        fun mainQueued(): Int = mainTasks.size

        fun drainWorker() {
            while (true) workerTasks.poll()?.run() ?: return
        }

        fun drainMain() {
            while (true) mainTasks.poll()?.invoke() ?: return
        }
    }

    private class RigCapture(private val startGate: CountDownLatch?) : OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = java.util.concurrent.CompletableFuture<Unit>()
        val startEntered = CountDownLatch(1)
        val stops = AtomicInteger()

        override fun start(): Boolean {
            startEntered.countDown()
            startGate?.let { assertTrue("start gate never opened", it.await(5, TimeUnit.SECONDS)) }
            return true
        }

        override fun stop() {
            stops.incrementAndGet()
            readerExitedAndReleased.complete(Unit)
        }
    }

    private class ScoringDetector : OpenWakeWordDetector {
        val accepted = AtomicInteger()

        override fun initialize(configurationValue: Any?) = Unit

        override fun pendingSamples(): Int = 0

        override fun accept(samples: FloatArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long) =
            score(sequence, firstStep, captureTimestampUs)

        override fun accept(samples: ShortArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long) =
            score(sequence, firstStep, captureTimestampUs)

        override fun reset() = Unit

        override fun close() = Unit

        private fun score(sequence: Long, step: Long, captureStartUs: Long): List<ScoreRecord> {
            accepted.incrementAndGet()
            return listOf(ScoreRecord(sequence, step, captureStartUs, captureStartUs + 80_000L, 0.9f, true))
        }
    }

    private fun assertInvalid(block: () -> Unit) {
        var invalid = false
        try {
            block()
        } catch (_: IllegalArgumentException) {
            invalid = true
        } catch (_: ArithmeticException) {
            invalid = true
        }
        assertTrue("invalid timestamp was accepted", invalid)
    }
}
