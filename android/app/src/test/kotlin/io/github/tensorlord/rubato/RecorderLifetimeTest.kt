package io.github.tensorlord.rubato

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.*
import org.junit.Test

class RecorderLifetimeTest {
    private val scenarios = javaClass.getResourceAsStream("/recorder_lifetime_cases.yaml")!!
        .bufferedReader().readLines().map { it.removePrefix("\uFEFF") }
        .associate { it.substringBefore(":").trim() to it.substringAfter(":").trim() }

    @Test
    fun partial_start_failure_releases_the_allocated_recorder_once() {
        assertEquals("released", scenarios.getValue("partialStartFailure"))
        val releases = AtomicInteger()
        val lifetime = RecorderLifetime<Any>({}, { releases.incrementAndGet() })
        assertTrue(lifetime.begin())
        assertTrue(lifetime.own(Any()))
        lifetime.finish()
        lifetime.finish()
        assertTrue(lifetime.awaitReleased(1000))
        assertEquals(1, releases.get())
    }

    @Test
    fun callbacks_are_registered_before_capture_and_preferred_device_failure_releases() {
        val expected = scenarios.getValue("startupOrder").split("|")
        val events = mutableListOf<String>()
        val lifetime = RecorderLifetime<Any>({}, { events.add("release") })
        assertTrue(lifetime.begin())
        val allocated = prepareOwnedRecorder(
            lifetime,
            { events.add("allocate"); Any() },
            { events.add("initialize") },
            { events.add("preferred") },
            { events.add("callbacks") },
            { events.add("capture") },
        )
        assertNotNull(allocated)
        assertEquals(expected, events)
        lifetime.finish()
        assertTrue(lifetime.awaitReleased(1000))

        val failedEvents = mutableListOf<String>()
        val partial = RecorderLifetime<Any>({}, { failedEvents.add("release") })
        assertTrue(partial.begin())
        try {
            prepareOwnedRecorder(
                partial,
                { failedEvents.add("allocate"); Any() },
                { failedEvents.add("initialize") },
                { failedEvents.add(scenarios.getValue("partialStartStage")); error("preferred device failed") },
                { failedEvents.add("callbacks") },
                { failedEvents.add("capture") },
            )
            fail("preferred input failure was ignored")
        } catch (_: IllegalStateException) {
            // The same cleanup scope owns a recorder after setup fails.
        } finally {
            partial.finish()
        }
        assertEquals(expected.take(3) + "release", failedEvents)
        assertTrue(partial.awaitReleased(1000))
    }

    @Test
    fun initialization_and_allocation_failures_settle_the_owned_lifetime() {
        assertEquals("allocatedThenReleased", scenarios.getValue("initializationFailure"))
        assertEquals("noRecorderToRelease", scenarios.getValue("allocationFailure"))
        listOf(true, false).forEach { allocationSucceeds ->
            val releases = AtomicInteger()
            val lifetime = RecorderLifetime<Any>({}, { releases.incrementAndGet() })
            assertTrue(lifetime.begin())
            try {
                prepareOwnedRecorder(
                    lifetime,
                    { if (!allocationSucceeds) error("allocation failed"); Any() },
                    { error("initialization failed") },
                    {}, {}, {},
                )
                fail("startup failure was ignored")
            } catch (_: IllegalStateException) {
                // Only a successfully returned allocation can be released.
            } finally { lifetime.finish() }
            assertTrue(lifetime.awaitReleased(1000))
            assertEquals(if (allocationSucceeds) 1 else 0, releases.get())
        }
    }

    @Test
    fun blocked_allocation_remains_owned_after_stop() {
        val allocating = CountDownLatch(1)
        val continueAllocation = CountDownLatch(1)
        val releases = AtomicInteger()
        val starts = AtomicInteger()
        val lifetime = RecorderLifetime<Any>({}, { releases.incrementAndGet() })
        val worker = Thread {
            lifetime.begin()
            try {
                prepareOwnedRecorder(
                    lifetime,
                    { allocating.countDown(); continueAllocation.await(); Any() },
                    {}, {}, {}, { starts.incrementAndGet() },
                )
            } finally { lifetime.finish() }
        }
        worker.start()
        assertTrue(allocating.await(1, TimeUnit.SECONDS))
        lifetime.requestStop()
        assertFalse(lifetime.readerExitedAndReleased.isDone)
        continueAllocation.countDown()
        worker.join(1000)
        assertTrue(lifetime.awaitReleased(1000))
        assertEquals(1, releases.get())
        assertEquals(0, starts.get())
    }

    @Test
    fun cleanup_completion_waits_for_actual_reader_thread_exit() {
        val readerEntered = CountDownLatch(1)
        val leaveReader = CountDownLatch(1)
        val readerThread = java.util.concurrent.atomic.AtomicReference<Thread>()
        val releaseSawExitedReader = java.util.concurrent.atomic.AtomicBoolean(false)
        val lifetime = RecorderLifetime<Any>({}, {
            releaseSawExitedReader.set(!readerThread.get().isAlive)
        })
        lifetime.begin()
        lifetime.own(Any())
        startRecorderReader({
            readerThread.set(Thread.currentThread())
            readerEntered.countDown()
            leaveReader.await()
        }, { lifetime.finish() })
        assertTrue(readerEntered.await(1, TimeUnit.SECONDS))
        lifetime.requestStop()
        assertFalse(lifetime.awaitReleased(captureTestDeadlines().teardownMs))
        leaveReader.countDown()
        assertTrue(lifetime.awaitReleased(1000))
        assertTrue(releaseSawExitedReader.get())
    }

    @Test
    fun stop_before_allocation_fences_start_and_keeps_cleanup_with_the_allocator() {
        assertEquals("releasedAfterAllocation", scenarios.getValue("stopDuringAllocation"))
        val releases = AtomicInteger()
        val lifetime = RecorderLifetime<Any>({}, { releases.incrementAndGet() })
        assertTrue(lifetime.begin())
        lifetime.requestStop()
        assertFalse(lifetime.readerExitedAndReleased.isDone)
        assertFalse(lifetime.own(Any()))
        lifetime.finish()
        assertTrue(lifetime.awaitReleased(1000))
        assertEquals(1, releases.get())
    }

    @Test
    fun stop_during_blocked_start_publishes_before_startup_returns() {
        assertEquals("releasedAfterStartup", scenarios.getValue("stopDuringStart"))
        val startEntered = CountDownLatch(1)
        val continueStart = CountDownLatch(1)
        val releases = AtomicInteger()
        val lifetime = RecorderLifetime<Any>({}, { releases.incrementAndGet() })
        val worker = Thread {
            lifetime.begin()
            lifetime.own(Any())
            startEntered.countDown()
            continueStart.await()
            lifetime.finish()
        }
        worker.start()
        assertTrue(startEntered.await(1, TimeUnit.SECONDS))
        lifetime.requestStop()
        assertFalse(lifetime.isActive())
        assertFalse(lifetime.readerExitedAndReleased.isDone)
        continueStart.countDown()
        worker.join(1000)
        assertTrue(lifetime.awaitReleased(1000))
        assertEquals(1, releases.get())
    }

    @Test
    fun activation_invalidation_does_not_wait_for_blocking_start() {
        val generation = OpenWakeWordCaptureGeneration()
        val entered = CountDownLatch(1)
        val proceed = CountDownLatch(1)
        val stopped = CountDownLatch(1)
        val activation = OpenWakeWordCaptureActivation<Any>(
            generation, Any(), { false }, {}, { stopped.countDown() },
        )
        var status: OpenWakeWordCaptureStartStatus? = null
        val start = Thread {
            status = activation.start(generation.current(), { Any() }, {
                entered.countDown()
                proceed.await()
                true
            }).status
        }
        start.start()
        assertTrue(entered.await(1, TimeUnit.SECONDS))
        val cancel = Thread { activation.invalidate() }
        cancel.start()
        assertTrue(stopped.await(1, TimeUnit.SECONDS))
        cancel.join(1000)
        proceed.countDown()
        start.join(1000)
        assertEquals(OpenWakeWordCaptureStartStatus.STALE, status)
    }

    @Test
    fun expired_source_lease_cannot_be_reused_until_cleanup_or_cleared_by_old_token() {
        val ownership = OpenWakeWordCaptureSourceOwnership()
        val first = ownership.reserveNative()!!
        assertTrue(first.acquired)
        assertTrue(ownership.markStopping(first.token))
        ownership.markUnavailable(first.token)
        assertEquals(NativeSourceState.UNAVAILABLE, ownership.nativeState())
        assertNull(ownership.reserveNative())
        assertFalse(ownership.reserve(OpenWakeWordCaptureSource.FRAME_FED))
        ownership.releaseNative(first.token)
        val second = ownership.reserveNative()!!
        ownership.releaseNative(first.token)
        assertEquals(OpenWakeWordCaptureSource.NATIVE, ownership.current())
        assertEquals(NativeSourceState.ACTIVE, ownership.nativeState())
        ownership.releaseNative(second.token)
        assertNull(ownership.current())
    }

    @Test
    fun reader_that_does_not_exit_is_not_reported_released_at_deadline() {
        assertEquals("unavailableUntilReaderExit", scenarios.getValue("readerDoesNotExit"))
        val lifetime = RecorderLifetime<Any>({}, {})
        lifetime.begin()
        lifetime.own(Any())
        lifetime.requestStop()
        assertFalse(lifetime.awaitReleased(10))
        lifetime.finish()
        assertTrue(lifetime.awaitReleased(1000))
    }
}

internal fun captureTestDeadlines(): CaptureDeadlines {
    val values = RecorderLifetimeTest::class.java.getResourceAsStream("/recorder_lifetime_cases.yaml")!!
        .bufferedReader().readLines().associate { it.substringBefore(":").trim() to it.substringAfter(":").trim() }
    return CaptureDeadlines(values.getValue("teardownDeadlineMs").toLong(), values.getValue("routeActivationDeadlineMs").toLong())
}
