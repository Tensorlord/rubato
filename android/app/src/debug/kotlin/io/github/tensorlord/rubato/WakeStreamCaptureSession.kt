package io.github.tensorlord.rubato

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** One detector step consumes this many new samples (80 ms at 16 kHz). */
internal const val WAKE_STREAM_STEP_SAMPLES = 1_280

internal enum class WakeStreamStopReason(val wireName: String) {
    FULL("full"),
    STOPPED("stopped"),
}

/** The phone's score for one step; the window ends at [endSample] counted from the first captured sample. */
internal data class WakeStreamStepScore(
    val step: Long,
    val endSample: Long,
    val windowStartUs: Long,
    val captureEndUs: Long,
    val score: Float,
    val wake: Boolean,
)

/**
 * One requested recording of the wake stream. [appendFrame] runs on the audio
 * capture thread and only copies; [recordScoredFrame] runs on the evaluation
 * thread and writes into arrays sized when the session is created. Neither
 * touches files; the service writes them after [await] returns.
 *
 * Stream positions are sample counts since the capture generation started, so a
 * score window can be placed exactly in the recorded samples.
 */
internal class WakeStreamCaptureSession(
    val request: WakeStreamCaptureRequest,
    val generation: Long,
    private val wallClockMs: () -> Long,
) {
    val buffer = WakeStreamPcmBuffer(request.samples)

    /**
     * The recorder as it is once the first sample is recorded. It is filled by the watcher thread
     * through [noteRecorderAtStart], because a request can arrive before the recorder exists.
     */
    @Volatile
    var recorderAtStart: Map<String, Any?> = emptyMap()
        private set

    /** First captured sample's position in the generation stream; -1 until the first frame. */
    @Volatile
    var firstSampleStreamIndex: Long = -1L
        private set

    @Volatile
    var startMonotonicUs: Long = 0L
        private set

    @Volatile
    var startWallClockMs: Long = 0L
        private set

    @Volatile
    var scoredThroughStreamIndex: Long = -1L
        private set

    private val scoreCapacity = request.samples / WAKE_STREAM_STEP_SAMPLES + 2
    private val steps = LongArray(scoreCapacity)
    private val endSamples = LongArray(scoreCapacity)
    private val windowStartsUs = LongArray(scoreCapacity)
    private val captureEndsUs = LongArray(scoreCapacity)
    private val scores = FloatArray(scoreCapacity)
    private val wakes = BooleanArray(scoreCapacity)

    @Volatile
    private var scoreCount = 0

    @Volatile
    var droppedScores = 0
        private set

    private val stopReason = AtomicReference<WakeStreamStopReason?>(null)
    private val done = CountDownLatch(1)

    val reason: WakeStreamStopReason? get() = stopReason.get()

    /** Capture thread: copies the frame; finishes the session when the buffer is full. */
    fun appendFrame(streamIndex: Long, samples: ShortArray, captureStartUs: Long) {
        if (stopReason.get() != null) return
        if (buffer.size == 0) {
            firstSampleStreamIndex = streamIndex
            startMonotonicUs = captureStartUs
            startWallClockMs = wallClockMs()
        }
        buffer.append(samples)
        if (buffer.isFull) finish(WakeStreamStopReason.FULL)
    }

    /** True once a sample is recorded or the session ended, so the recorder can be described. */
    fun awaitFirstSampleOrEnd(): Boolean {
        while (stopReason.get() == null && firstSampleStreamIndex < 0L) Thread.sleep(FIRST_SAMPLE_POLL_MS)
        return firstSampleStreamIndex >= 0L
    }

    fun noteRecorderAtStart(recorder: Map<String, Any?>) {
        recorderAtStart = recorder
    }

    /** First call wins; wakes the thread waiting in [await]. */
    fun finish(why: WakeStreamStopReason) {
        if (stopReason.compareAndSet(null, why)) done.countDown()
    }

    fun await() = done.await()

    /** True when the evaluation thread has scored every frame that holds recorded samples. */
    fun awaitScoresThroughCapturedSamples(timeoutMs: Long): Boolean {
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs)
        while (true) {
            val first = firstSampleStreamIndex
            if (first < 0L || scoredThroughStreamIndex >= first + buffer.size) return true
            if (System.nanoTime() >= deadline) return false
            Thread.sleep(SCORE_DRAIN_POLL_MS)
        }
    }

    /**
     * True while the capture is in progress, and afterwards for a frame that starts before the end of
     * the recorded samples (the evaluator may score it once the buffer is full).
     */
    fun coversFrameAt(frameStartStreamIndex: Long): Boolean {
        if (stopReason.get() == null) return true
        val first = firstSampleStreamIndex
        return first >= 0L && frameStartStreamIndex < first + buffer.size
    }

    /**
     * Evaluation thread: [frameEndStreamIndex] is the stream position after the
     * scored frame and [pendingSamples] the samples the detector kept for its
     * next window, so the last record's window ends at their difference and
     * each earlier one a step earlier. Only windows ending inside the recorded
     * samples are kept.
     */
    fun recordScoredFrame(
        frameEndStreamIndex: Long,
        pendingSamples: Int,
        records: List<ScoreRecord>,
    ) {
        val first = firstSampleStreamIndex
        if (first >= 0L) {
            val lastEnd = frameEndStreamIndex - pendingSamples
            // Once the session has ended the buffer size is final; a stopped session holds fewer samples than requested.
            val recordedEnd = first + if (stopReason.get() != null) buffer.size else request.samples
            records.forEachIndexed { index, record ->
                val end = lastEnd - WAKE_STREAM_STEP_SAMPLES.toLong() * (records.size - 1 - index)
                if (end > first && end <= recordedEnd) {
                    store(record, end - first)
                }
            }
        }
        scoredThroughStreamIndex = frameEndStreamIndex
    }

    private fun store(record: ScoreRecord, endSample: Long) {
        val slot = scoreCount
        if (slot == scoreCapacity) {
            droppedScores++
            return
        }
        steps[slot] = record.step
        endSamples[slot] = endSample
        windowStartsUs[slot] = record.windowStartUs
        captureEndsUs[slot] = record.captureEndUs
        scores[slot] = record.score
        wakes[slot] = record.wake
        scoreCount = slot + 1
    }

    /** Scores kept so far, oldest first; call after the evaluation thread has drained. */
    fun stepScores(): List<WakeStreamStepScore> = List(scoreCount) {
        WakeStreamStepScore(steps[it], endSamples[it], windowStartsUs[it], captureEndsUs[it], scores[it], wakes[it])
    }

    private companion object {
        const val SCORE_DRAIN_POLL_MS = 10L
        const val FIRST_SAMPLE_POLL_MS = 5L
    }
}
