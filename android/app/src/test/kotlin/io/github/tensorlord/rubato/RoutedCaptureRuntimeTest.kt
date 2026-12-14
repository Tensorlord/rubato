package io.github.tensorlord.rubato

import android.content.ContextWrapper
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.*
import org.junit.Test

class RoutedCaptureRuntimeTest {
    @Test
    fun stopped_start_holds_the_source_through_deadline_until_actual_cleanup() {
        val entered = CountDownLatch(1)
        val continueStart = CountDownLatch(1)
        val stopObserved = CountDownLatch(1)
        val startCompleted = CountDownLatch(1)
        val cleanup = CompletableFuture<Unit>()
        val ownership = OpenWakeWordCaptureSourceOwnership()
        var worker: Thread? = null
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
            workerPost = { task -> Thread(task).also { worker = it; it.start() }; true },
            initiallyInitialized = true,
            sourceOwnership = ownership,
            captureDeadlinesOverride = captureTestDeadlines(),
            nativeCaptureFactoryOverride = { _, _, _, _, _ ->
                object : OpenWakeWordAudioCaptureHandle {
                    override val readerExitedAndReleased = cleanup
                    override fun start(): Boolean {
                        entered.countDown()
                        continueStart.await()
                        return true
                    }
                    override fun stop() { stopObserved.countDown() }
                }
            },
        )
        val starting = RecordingResult { startCompleted.countDown() }
        runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), starting)
        assertTrue(entered.await(1, TimeUnit.SECONDS))

        val stopped = RecordingResult()
        runtime.stopCapture(stopped)
        assertTrue(stopObserved.await(1, TimeUnit.SECONDS))
        assertEquals(1, stopped.successes)
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(1)
        while (ownership.nativeState() != NativeSourceState.UNAVAILABLE && System.nanoTime() < limit) {
            Thread.yield()
        }
        assertEquals(NativeSourceState.UNAVAILABLE, ownership.nativeState())
        val frame = RecordingResult()
        runtime.claimFrameFedCapture(frame)
        assertEquals(1, frame.errors)
        val retry = RecordingResult()
        runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), retry)
        assertEquals(1, retry.errors)

        continueStart.countDown()
        assertTrue(startCompleted.await(1, TimeUnit.SECONDS))
        worker?.join(1000)
        assertEquals(1, starting.errors)
        assertEquals(OpenWakeWordCaptureSource.NATIVE, ownership.current())
        cleanup.complete(Unit)
        assertNull(ownership.current())
        val afterCleanup = RecordingResult()
        runtime.claimFrameFedCapture(afterCleanup)
        assertEquals(1, afterCleanup.successes)
    }

    @Test
    fun failed_start_with_blocked_cleanup_becomes_unavailable_until_cleanup() {
        val scenario = javaClass.getResourceAsStream("/recorder_lifetime_cases.yaml")!!.bufferedReader().readLines()
            .single { it.startsWith("failedStartupCleanup:") }.substringAfter(":").trim()
        assertEquals("unavailableUntilRelease", scenario)
        val cleanup = CompletableFuture<Unit>()
        val ownership = OpenWakeWordCaptureSourceOwnership()
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            sourceOwnership = ownership,
            captureDeadlinesOverride = captureTestDeadlines(),
            nativeCaptureFactoryOverride = { _, _, _, _, _ ->
                object : OpenWakeWordAudioCaptureHandle {
                    override val readerExitedAndReleased = cleanup
                    override fun start() = false
                    override fun stop() = Unit
                }
            },
        )
        val start = RecordingResult()
        runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), start)
        assertEquals(1, start.errors)
        val limit = System.nanoTime() + TimeUnit.SECONDS.toNanos(1)
        while (ownership.nativeState() != NativeSourceState.UNAVAILABLE && System.nanoTime() < limit) {
            Thread.yield()
        }
        assertEquals(NativeSourceState.UNAVAILABLE, ownership.nativeState())
        val refused = RecordingResult()
        runtime.claimFrameFedCapture(refused)
        assertEquals(1, refused.errors)
        cleanup.complete(Unit)
        val afterCleanup = RecordingResult()
        runtime.claimFrameFedCapture(afterCleanup)
        assertEquals(1, afterCleanup.successes)
    }

    private class RecordingResult(private val completed: () -> Unit = {}) : MethodChannel.Result {
        @Volatile var successes = 0
        @Volatile var errors = 0
        override fun success(result: Any?) { successes++; completed() }
        override fun error(code: String, message: String?, details: Any?) { errors++; completed() }
        override fun notImplemented() { completed() }
    }
}
