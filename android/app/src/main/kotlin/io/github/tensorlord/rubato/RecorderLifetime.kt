package io.github.tensorlord.rubato

import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * One cleanup owner spans allocation, startup and the reader. A stop publishes
 * cancellation immediately; the potentially blocking platform stop runs away
 * from the caller. Only the startup/reader owner calls finish after it exits.
 */
internal class RecorderLifetime<T>(
    private val stopRecorder: (T) -> Unit,
    private val releaseRecorder: (T) -> Unit,
) {
    private val lock = Any()
    private var cancelled = false
    private var startupBegun = false
    private var allocated: T? = null
    private var stopFinished: CountDownLatch? = null
    private var finished = false
    val readerExitedAndReleased = CompletableFuture<Unit>()

    fun begin(): Boolean = synchronized(lock) {
        if (cancelled || finished || startupBegun) return@synchronized false
        startupBegun = true
        true
    }

    fun own(recorder: T): Boolean = synchronized(lock) {
        check(startupBegun && allocated == null && !finished)
        allocated = recorder
        !cancelled
    }

    fun isActive(): Boolean = synchronized(lock) { !cancelled && !finished }

    /** The allocated recorder until the cleanup owner has finished, else null (read-only diagnostics). */
    fun liveRecorder(): T? = synchronized(lock) { if (finished) null else allocated }

    fun requestStop() {
        val recorder: T
        val done: CountDownLatch
        synchronized(lock) {
            cancelled = true
            if (!startupBegun) {
                finished = true
                readerExitedAndReleased.complete(Unit)
                return
            }
            val value = allocated ?: return
            if (finished || stopFinished != null) return
            recorder = value
            done = CountDownLatch(1)
            stopFinished = done
        }
        Thread({
            try {
                stopRecorder(recorder)
            } catch (_: Throwable) {
                // Cleanup still attempts stop and release after the reader exits.
            } finally {
                done.countDown()
            }
        }, "audio-record-stop").apply { isDaemon = true; start() }
    }

    /** Called exactly once, by startup on failure or by the reader on exit. */
    fun finish() {
        val recorder: T?
        val stopping: CountDownLatch?
        synchronized(lock) {
            if (finished) return
            finished = true
            cancelled = true
            recorder = allocated
            stopping = stopFinished
        }
        try {
            // Do not release underneath a platform stop still in progress.
            stopping?.await()
            if (recorder != null) {
                try {
                    stopRecorder(recorder)
                } catch (_: Throwable) {
                    // An unstarted or already stopped recorder still needs release.
                }
                releaseRecorder(recorder)
            }
            readerExitedAndReleased.complete(Unit)
        } catch (error: Throwable) {
            if (error is InterruptedException) Thread.currentThread().interrupt()
            // Failure is not evidence that hardware ownership was released.
            readerExitedAndReleased.completeExceptionally(error)
        }
    }

    fun awaitReleased(deadlineMs: Long): Boolean = try {
        readerExitedAndReleased.get(deadlineMs, TimeUnit.MILLISECONDS)
        true
    } catch (error: InterruptedException) {
        Thread.currentThread().interrupt()
        false
    } catch (_: Exception) {
        false
    }
}

/** All fallible setup after allocation belongs to the same lifetime. */
internal fun <T> prepareOwnedRecorder(
    lifetime: RecorderLifetime<T>,
    allocate: () -> T,
    initialize: (T) -> Unit,
    selectInput: (T) -> Unit,
    registerCallbacks: (T) -> Unit,
    startCapture: (T) -> Unit,
): T? {
    if (!lifetime.isActive()) return null
    val recorder = allocate()
    if (!lifetime.own(recorder)) return null
    initialize(recorder)
    selectInput(recorder)
    if (!lifetime.isActive()) return null
    registerCallbacks(recorder)
    if (!lifetime.isActive()) return null
    startCapture(recorder)
    return if (lifetime.isActive()) recorder else null
}

/** The cleanup callback runs only after the reader thread has terminated. */
internal fun startRecorderReader(read: () -> Unit, afterExit: () -> Unit) {
    val startupFinished = CountDownLatch(1)
    val readerStarted = java.util.concurrent.atomic.AtomicBoolean(false)
    val reader = Thread(read, "openwakeword-audiorecord").apply { isDaemon = true }
    val watcher = Thread({
        startupFinished.await()
        if (readerStarted.get()) reader.join()
        afterExit()
    }, "audio-record-cleanup").apply { isDaemon = true }
    watcher.start()
    try {
        reader.start()
        readerStarted.set(true)
    } finally {
        startupFinished.countDown()
    }
}
