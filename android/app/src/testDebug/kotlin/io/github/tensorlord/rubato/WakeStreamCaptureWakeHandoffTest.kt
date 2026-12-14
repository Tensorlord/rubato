package io.github.tensorlord.rubato

import android.content.ContextWrapper
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentLinkedQueue
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private const val FRAME_SAMPLES = 512
private const val STEP_SAMPLES = 1_280
private const val WAIT_MS = 10_000L

/**
 * What the app receives from the channel runtime while the debug capture records. The runtime and the
 * capture tap are the real ones; the detector wakes on every step, and the app side stands for the Dart
 * controller, which on a wake starts a command recording and thereby stops wake listening.
 * The tap keeps the files directory of the first capture in the test JVM, so this is the one test that
 * gives it one.
 */
class WakeStreamCaptureWakeHandoffTest {
    @get:Rule
    val folder = TemporaryFolder()

    @Test
    fun aWakeStartsACommandRecordingOnlyOutsideACapture() {
        val files = folder.root
        val app = App(files)
        val directory = File(files, WakeStreamCaptureRequest.DIRECTORY_NAME).apply { mkdirs() }
        val request = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        val partial = File(directory, request.name + ".partial").apply { writeText("""{"seconds": 1}""") }
        check(partial.renameTo(request))
        app.startWakeListening()
        awaitThat("the request is taken") { !request.exists() }
        // The watcher arms the capture right after it removes the request file.
        Thread.sleep(200)

        // One second is 16,000 samples: the 32nd frame of 512 fills the recording.
        repeat(32) { app.deliverFrame() }

        assertEquals("command recordings during the capture", 0, app.commandStarts)
        assertEquals(List(12) { false }, app.wakeFlags)
        awaitThat("the sidecar is written") { sidecars(directory).isNotEmpty() }
        val sidecar = JSONObject(sidecars(directory).single().readText())
        assertEquals("full", sidecar.getString("stop_reason"))
        assertEquals(16_000, sidecar.getInt("sample_count"))
        assertEquals("withheld", sidecar.getString("wake_handoff"))
        val scores = sidecar.getJSONArray("scores")
        assertEquals(12, scores.length())
        for (index in 0 until scores.length()) assertTrue(scores.getJSONObject(index).getBoolean("wake"))

        // The next step ends at sample 16,640, in the 33rd frame.
        app.deliverFrame()

        assertEquals("command recordings after the capture", 1, app.commandStarts)
        assertEquals(true, app.wakeFlags.last())
    }

    private fun sidecars(directory: File): List<File> =
        directory.listFiles { file -> file.name.startsWith("wake-stream-") && file.name.endsWith(".json") }
            .orEmpty().toList()

    private fun awaitThat(what: String, done: () -> Boolean) {
        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (!done()) {
            check(System.nanoTime() < deadline) { "timed out waiting until $what" }
            Thread.sleep(2)
        }
    }

    private class App(files: File) {
        private val workerTasks = ConcurrentLinkedQueue<Runnable>()
        private var submit: ((ShortArray, Long) -> Boolean)? = null
        private var frames = 0
        val wakeFlags = mutableListOf<Boolean>()
        var commandStarts = 0
            private set

        private val context = object : ContextWrapper(null) {
            override fun getFilesDir(): File = files
        }

        private val runtime = OpenWakeWordChannelRuntime(
            context,
            platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }, { 0L }),
            workerPost = { workerTasks.add(it); true },
            initiallyInitialized = true,
            captureDeadlinesOverride = captureTestDeadlines(),
            nativeCaptureFactoryOverride = { _, _, _, submitFrame, _ ->
                submit = submitFrame
                object : OpenWakeWordAudioCaptureHandle {
                    override val readerExitedAndReleased = CompletableFuture<Unit>()
                    override fun start() = true
                    override fun stop() { readerExitedAndReleased.complete(Unit) }
                }
            },
            detectorOverride = EveryStepWakes(),
            monotonicUs = { 0L },
        )

        fun startWakeListening() {
            runtime.setEventSink(object : EventChannel.EventSink {
                override fun success(event: Any?) {
                    val values = event as Map<*, *>
                    if (values["type"] != "score") return
                    val wake = values["wake"] as Boolean
                    wakeFlags.add(wake)
                    if (wake) {
                        commandStarts++
                        runtime.reset(Ignored)
                    }
                }
                override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) = Unit
                override fun endOfStream() = Unit
            })
            runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), Ignored)
            drain()
        }

        fun deliverFrame() {
            val delivered = checkNotNull(submit)(ShortArray(FRAME_SAMPLES), frames * 32_000L)
            check(delivered) { "frame ${frames + 1} was refused: wake listening has stopped" }
            frames++
            drain()
        }

        private fun drain() {
            while (true) workerTasks.poll()?.run() ?: return
        }
    }

    private object Ignored : MethodChannel.Result {
        override fun success(result: Any?) = Unit
        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) = Unit
        override fun notImplemented() = Unit
    }

    /** One record per 1,280 samples, each a wake. */
    private class EveryStepWakes : OpenWakeWordDetector {
        private var pending = 0
        override fun initialize(configurationValue: Any?) = Unit
        override fun pendingSamples(): Int = pending
        override fun accept(samples: FloatArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long) =
            score(samples.size, sequence, firstStep)
        override fun accept(samples: ShortArray, captureTimestampUs: Long, sequence: Long, firstStep: Long, dartStartUs: Long) =
            score(samples.size, sequence, firstStep)
        override fun reset() { pending = 0 }
        override fun close() = Unit

        private fun score(count: Int, sequence: Long, firstStep: Long): List<ScoreRecord> {
            pending += count
            val records = mutableListOf<ScoreRecord>()
            while (pending >= STEP_SAMPLES) {
                pending -= STEP_SAMPLES
                records.add(ScoreRecord(sequence, firstStep + records.size, 0L, 0L, 0.99f, true))
            }
            return records
        }
    }
}
