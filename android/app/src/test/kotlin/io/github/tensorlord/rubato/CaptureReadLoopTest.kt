package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

// Expectations come from what a headset command capture needs, not from the loop:
// the command recorder starts before the SCO link is live and must carry a whole utterance (the
// 10 s cap) whatever its hardware timestamps do, because the timestamp only dates a batch; what
// proves the reader live is that full frames keep arriving at the pace of the monotonic clock.
// Each ending names its check with a fixed reason and carries the numbers of the failing comparison.
// Every clock reading below is the script's own: one frame is 512 samples = 32 ms at 16 kHz.

/** One 512-sample 16-bit mono frame. */
private const val FRAME_BYTES = 1024

/** The hardware clock reads this at the first frame and advances one frame (32 ms) per read. */
private const val NANO_BASE = 1_000_000_000L
private const val NANO_PER_READ = 32_000_000L

/** The monotonic clock at script time zero; it advances with every read by what that read takes. */
private const val CLOCK_BASE_NANOS = 100_000_000_000_000L
private const val FRAME_MS = 32L
private const val FRAME_US = 32_000L
private const val SCO_ID = 41
private const val OTHER_ID = 7
private const val WINDOW_MS = 1_500L
private const val SETTLE_MS = 50L

/** The utterance cap of a command: 10 s of frames, rounded up to a whole number of 32 ms reads. */
private const val UTTERANCE_CAP_READS = 313
private val EXPECTED_FORMAT = CapturePcmFormat(16_000, 1, 2)

private class Step(
    /** What the platform read returns: the byte count, or a negative error. */
    val count: Int = FRAME_BYTES,
    val noTimestamp: Boolean = false,
    val futureTimestamp: Boolean = false,
    /** The hardware stamps this read this much later than its frame position says. */
    val lateHardwareNs: Long = 0L,
    /** How much monotonic time the read takes. */
    val takesMs: Long = FRAME_MS,
    /** The frame holds only zero samples instead of the read's own number. */
    val silent: Boolean = false,
    val onRead: () -> Unit = {},
)

private class Ending(val reason: RecorderStopReason, val failureType: String, val atMs: Long, metricsText: String) {
    /** The numeric diagnostics of that moment as key to value. */
    val metrics: Map<String, Long> = parseMetrics(metricsText)
}

private fun parseMetrics(text: String): Map<String, Long> =
    text.split(" ").filter { it.isNotEmpty() }.associate { pair ->
        val parts = pair.split("=")
        assertEquals("a pair is key=integer: $pair", 2, parts.size)
        parts[0] to parts[1].toLong()
    }

/** Scripts the platform recorder and its observation; read number N carries the sample value N. */
private class Harness {
    var steps: List<Step> = emptyList()
    var nowMs = 0L
    var inputId = SCO_ID
    var silenced = false
    var clientFormat = EXPECTED_FORMAT
    var revision = 0L
    var reportedSampleRate = 16_000
    var refuseSubmit = false
    var stopped = false

    /** Hardware position = frames delivered so far + this; a stream restart makes it negative. */
    var hardwareOffset = 0L
    var onWait: (Int) -> Unit = {}
    var reads = 0
    val waits = mutableListOf<Long>()
    val endings = mutableListOf<Ending>()
    val tolerated = mutableListOf<RecorderStopReason>()
    val firstClockOrigin = mutableListOf<String>()
    val submitted = mutableListOf<Pair<Int, Long>>()
    var diagnostics = ""
    private var delivered = 0L
    private var lastIndex = 0

    private fun snapshot() = CaptureRecordingSnapshot(CaptureInputDevice(inputId, 7), clientFormat, null, silenced)

    private val source = object : CapturePcmSource {
        override fun read(buffer: ByteArray): Int {
            val index = reads++
            lastIndex = index
            val step = steps[index]
            step.onRead()
            nowMs += step.takesMs
            if (step.count > 0) {
                for (offset in 0 until step.count step 2) {
                    buffer[offset] = if (step.silent) 0 else (index and 0xff).toByte()
                    buffer[offset + 1] = if (step.silent) 0 else (index shr 8).toByte()
                }
                delivered += step.count / 2
            }
            return step.count
        }

        override val sampleRate: Int get() = reportedSampleRate

        override fun timestamp(): CapturePcmTimestamp? {
            val step = steps[lastIndex]
            if (step.noTimestamp) return null
            val nano = if (step.futureTimestamp) Long.MAX_VALUE else NANO_BASE + lastIndex * NANO_PER_READ + step.lateHardwareNs
            return CapturePcmTimestamp(delivered + hardwareOffset, nano)
        }
    }

    private val observation = object : CaptureObservation {
        override fun revision(): Long = revision
        override fun snapshot(): CaptureRecordingSnapshot = this@Harness.snapshot()
        override fun submitIfStable(
            expectedRevision: Long,
            expected: CaptureRecordingSnapshot,
            submit: () -> Boolean,
        ): Boolean? = if (revision != expectedRevision || this@Harness.snapshot() != expected) null else submit()

        override fun waitForChange(maxWaitMs: Long) {
            waits += maxWaitMs
            nowMs += maxWaitMs
            onWait(waits.size)
        }
    }

    private val verifier = CaptureAdmissionVerifier(
        CaptureInputKindVerifier { _, requestedId, observed ->
            val input = observed.input
            when {
                input == null -> InputKindVerification.UNVERIFIABLE
                input.id == requestedId -> InputKindVerification.VERIFIED
                else -> InputKindVerification.MISMATCH
            }
        },
        CaptureInputKind.BLUETOOTH_SCO,
        SCO_ID,
        EXPECTED_FORMAT,
    )

    fun run(windowMs: Long, policy: CaptureTimestampPolicy = CaptureTimestampPolicy.HARDWARE_REQUIRED) {
        val loop = CaptureReadLoop(
            source = source,
            observation = observation,
            verifier = verifier,
            expectedSampleRate = 16_000,
            clockOffsetUs = 0L,
            tolerance = LinkUpTolerance(windowMs) { nowMs },
            timestamps = policy,
            settleWaitMs = SETTLE_MS,
            awaitSlot = { true },
            isActive = { reads < steps.size && !stopped },
            submit = { samples, startUs ->
                if (refuseSubmit) {
                    false
                } else {
                    submitted += samples[0].toInt() to startUs
                    true
                }
            },
            onVerification = {},
            fail = { reason, text, metrics -> endings += Ending(reason, text, nowMs, metrics) },
            tolerated = { tolerated += it },
            onFirstClockOrigin = { firstClockOrigin += it },
            nowNanoTime = { CLOCK_BASE_NANOS + nowMs * 1_000_000L },
        )
        loop.run()
        diagnostics = loop.diagnosticsText()
    }

    val submittedReads: List<Int> get() = submitted.map { it.first }
}

class CaptureReadLoopTest {
    private fun normal(count: Int) = List(count) { Step() }

    /** A hardware-dated read ends at hardware time base + N frames; its first frame started one frame earlier. */
    private fun hardwareStartUs(read: Int) = (NANO_BASE + read * NANO_PER_READ) / 1_000L - FRAME_US

    /** A clock-dated read returned at script time (N + 1) frames; its first frame started one frame earlier. */
    private fun clockStartUs(read: Int) = CLOCK_BASE_NANOS / 1_000L + (read + 1) * FRAME_US - FRAME_US

    private fun assertCarriedThrough(h: Harness, before: List<Int>, transition: Set<Int>, firstSteadyRead: Int) {
        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        // Before the link-up the reader delivered frames (the very first read is always discarded).
        assertTrue(h.submittedReads.containsAll(before))
        // The reads that carried the transition never reached the consumer.
        assertTrue(h.submittedReads.none { it in transition })
        // After it, frames flow again.
        assertTrue(h.submittedReads.count { it >= firstSteadyRead } >= 2)
    }

    @Test
    fun a_command_recorder_survives_a_stream_restart_and_a_whole_utterance_with_clock_dated_batches() {
        val h = Harness()
        // Read 4: the platform restarts the input stream, so its hardware position counts 2,048 frames
        // lower from then on and stays below the frames read for the rest of the capture.
        h.steps = normal(4) + Step(onRead = { h.hardwareOffset = -2048L }) + normal(UTTERANCE_CAP_READS + 40)

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        val total = 4 + 1 + UTTERANCE_CAP_READS + 40
        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        assertEquals(total, h.reads)
        // Only the very first read is discarded; every later one reaches the consumer.
        assertEquals((1 until total).toList(), h.submittedReads)
        // Reads 1-3 carry the hardware time; from the restart on, the clock time.
        h.submitted.forEach { (read, startUs) ->
            assertEquals(if (read < 4) hardwareStartUs(read) else clockStartUs(read), startUs)
        }
        assertEquals(emptyList<RecorderStopReason>(), h.tolerated)
        assertEquals(1, h.firstClockOrigin.size)
        val metrics = parseMetrics(h.diagnostics)
        assertEquals(total.toLong(), metrics["reads"])
        assertEquals(3L, metrics["hw_ok"])
        assertEquals((total - 4).toLong(), metrics["clock"])
        assertEquals((total - 4).toLong(), metrics["rej_behind_read"])
        assertEquals(5L, metrics["first_bad"])
        // The last rejection: position 2,048 below the 512 that this read added, i.e. 1,536 frames behind.
        assertEquals(-1_536L, metrics["last_rej_ahead"])
        assertEquals(0L, metrics["lag_us"])
    }

    @Test
    fun the_diagnostics_end_at_the_frames_read_and_count_what_the_audio_held() {
        val h = Harness()
        // Read 0 is discarded before it is counted. Reads 1-3 are all zero, reads 4-9 carry the values 4-9.
        h.steps = normal(1) + List(3) { Step(silent = true) } + normal(6)

        h.run(WINDOW_MS)

        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        val metrics = parseMetrics(h.diagnostics)
        assertEquals(10L, metrics["reads"])
        assertEquals(10 * 512L, metrics["end_pos"])
        assertEquals(3L, metrics["zero_frames"])
        assertEquals(false, metrics.containsKey("loud_frames"))
        assertEquals(9L, metrics["peak"])
    }

    @Test
    fun the_diagnostics_never_hold_more_pairs_than_the_bound_the_transport_grammars_accept() {
        val diagnostics = CaptureDiagnostics()
        diagnostics.fullRead()
        TimestampCheck.values().forEach { check ->
            diagnostics.rejected(
                check, CapturePcmTimestamp(2_048L, 2L), 512L, 3L, CapturePcmTimestamp(1_024L, 1L), 5L, 4L,
            )
        }
        diagnostics.hardwareOrigin()
        diagnostics.clockOrigin()
        diagnostics.pacing(1L)
        diagnostics.position(512L)
        diagnostics.content(ShortArray(512) { 1 })

        // The fullest text: every counter, every rejection key and the last rejection's seven numbers.
        assertEquals(24, diagnostics.text().split(" ").size)
        assertTrue(diagnostics.text().split(" ").size <= CaptureDiagnostics.MAX_PAIRS)
    }

    @Test
    fun a_link_up_that_announces_itself_and_restarts_the_stream_does_not_end_the_reader() {
        val h = Harness()
        // Read 4: the route callbacks fire. Read 5: the stream restarts (position 2,560 lower).
        h.steps = normal(4) + Step(onRead = { h.revision++ }) + Step(onRead = { h.hardwareOffset = -2560L }) + normal(5)

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        assertCarriedThrough(h, before = listOf(1, 2, 3), transition = setOf(4, 5), firstSteadyRead = 6)
        assertEquals(emptyList<RecorderStopReason>(), h.tolerated)
        h.submitted.forEach { (read, startUs) ->
            assertEquals(if (read < 4) hardwareStartUs(read) else clockStartUs(read), startUs)
        }
    }

    @Test
    fun an_unavailable_hardware_timestamp_dates_that_batch_by_the_clock_and_the_next_by_the_hardware_again() {
        val h = Harness()
        h.steps = normal(4) + Step(noTimestamp = true) + normal(4)

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        assertEquals((1..8).toList(), h.submittedReads)
        h.submitted.forEach { (read, startUs) ->
            assertEquals(if (read == 4) clockStartUs(read) else hardwareStartUs(read), startUs)
        }
        val metrics = parseMetrics(h.diagnostics)
        assertEquals(1L, metrics["rej_unavailable"])
        assertEquals(1L, metrics["clock"])
        assertEquals(7L, metrics["hw_ok"])
    }

    @Test
    fun a_hardware_stamp_that_arrives_late_once_costs_one_clock_dated_batch_and_not_the_capture() {
        val h = Harness()
        // Read 100 is stamped 64 ms late, so read 101 (32 ms after it) dates before its predecessor.
        h.steps = normal(100) + Step(lateHardwareNs = 64_000_000L) + normal(299)

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        assertEquals((1 until 400).toList(), h.submittedReads)
        h.submitted.forEach { (read, startUs) ->
            val expected = when (read) {
                100 -> hardwareStartUs(read) + 64_000L
                101 -> clockStartUs(read)
                else -> hardwareStartUs(read)
            }
            assertEquals(expected, startUs)
        }
        val metrics = parseMetrics(h.diagnostics)
        assertEquals(1L, metrics["rej_origin_order"])
        assertEquals(1L, metrics["clock"])
        assertEquals(398L, metrics["hw_ok"])
        // Read 101 dated 32 ms after the previous batch's frame position but 32 ms before its stamped origin.
        assertEquals(-32_000L, metrics["last_rej_d_org"])
    }

    @Test
    fun a_required_hardware_stamp_that_arrives_late_ends_the_reader_with_the_numbers_of_the_comparison() {
        val h = Harness()
        h.steps = normal(100) + Step(lateHardwareNs = 64_000_000L) + normal(10)

        h.run(windowMs = 0L)

        val ending = h.endings.first()
        assertEquals(RecorderStopReason.TIMESTAMP_INVALID, ending.reason)
        assertEquals("AudioRecord timestamp invalid", ending.failureType)
        assertEquals(102, h.reads)
        assertEquals(1L, ending.metrics["rej_origin_order"])
        // Against the previous accepted stamp: 512 frames further, 32 ms earlier by the hardware clock.
        assertEquals(512L, ending.metrics["last_rej_d_pos"])
        assertEquals(-32_000_000L, ending.metrics["last_rej_d_ns"])
        assertEquals(-32_000L, ending.metrics["last_rej_d_org"])
        assertEquals(102L, ending.metrics["reads"])
        // Reads 1-100 were dated by the hardware (read 0 is discarded before it is dated).
        assertEquals(100L, ending.metrics["hw_ok"])
    }

    @Test
    fun a_position_below_the_frames_read_is_reported_with_its_position_and_the_frames_read() {
        val h = Harness()
        // Read 4 reports a position 2,048 lower: 5 * 512 - 2,048 = 512 while 4 * 512 = 2,048 frames were read before it.
        h.steps = normal(4) + Step(onRead = { h.hardwareOffset = -2048L }) + normal(2)

        h.run(windowMs = 0L)

        val ending = h.endings.first()
        assertEquals(RecorderStopReason.TIMESTAMP_INVALID, ending.reason)
        assertEquals(512L, ending.metrics["last_rej_pos"])
        assertEquals(2_048L, ending.metrics["last_rej_read"])
        assertEquals(-1_536L, ending.metrics["last_rej_ahead"])
        assertEquals(1L, ending.metrics["rej_behind_read"])
        assertEquals(5L, ending.metrics["first_bad"])
    }

    @Test
    fun a_timestamp_rejection_ends_a_required_reader_even_inside_the_link_up_window() {
        val h = Harness()
        h.steps = normal(4) + Step(onRead = { h.hardwareOffset = -2048L }) + normal(3)

        h.run(WINDOW_MS)

        assertEquals(RecorderStopReason.TIMESTAMP_INVALID, h.endings.first().reason)
        assertEquals(emptyList<RecorderStopReason>(), h.tolerated)
        assertEquals(listOf(1, 2, 3), h.submittedReads)
    }

    @Test
    fun a_reader_that_stalls_after_the_window_ends_once_the_frames_read_trail_the_clock_by_more_than_a_second() {
        val h = Harness()
        // 60 healthy reads take the clock past the window (1,500 ms); then every read takes 400 ms for
        // 32 ms of frames, so the frames fall 368 ms further behind the clock with each read.
        h.steps = normal(60) + List(10) { Step(takesMs = 400L) }

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        val ending = h.endings.first()
        assertEquals(RecorderStopReason.CLOCK_PACING_LOST, ending.reason)
        // 368 ms behind after the first stalled read, 736 after the second, 1,104 after the third.
        assertEquals(63, h.reads)
        assertEquals(61, h.submittedReads.last())
        assertEquals(1_104_000L, ending.metrics["lag_us"])
        assertEquals(1_104_000L, ending.metrics["max_lag_us"])
    }

    @Test
    fun a_stream_that_replays_frames_faster_than_the_clock_runs_ends_the_reader() {
        val h = Harness()
        // After the window, reads that take no time at all: each adds 32 ms of frames and no clock.
        h.steps = normal(60) + List(60) { Step(takesMs = 0L) }

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        val ending = h.endings.first()
        assertEquals(RecorderStopReason.CLOCK_PACING_LOST, ending.reason)
        // The frames lead the clock by 32 ms more with each read: 32 * 32 = 1,024 ms is the first beyond a second.
        assertEquals(60 + 32, h.reads)
        assertEquals(-1_024_000L, ending.metrics["lag_us"])
    }

    @Test
    fun a_gap_inside_the_link_up_window_does_not_count_against_the_pacing() {
        val h = Harness()
        // Three reads of 400 ms right after the start (inside the window), then healthy reads far past it.
        h.steps = normal(3) + List(3) { Step(takesMs = 400L) } + normal(40)

        h.run(WINDOW_MS, CaptureTimestampPolicy.HARDWARE_OR_CLOCK)

        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        assertEquals(46, h.reads)
    }

    @Test
    fun a_platform_read_error_and_a_short_read_at_link_up_do_not_end_the_reader() {
        val h = Harness()
        // Read 4 fails with ERROR_DEAD_OBJECT (-6); read 5 returns half a frame.
        h.steps = normal(4) + Step(count = -6) + Step(count = 512) + normal(4)

        h.run(WINDOW_MS)

        assertCarriedThrough(h, before = listOf(1, 2, 3), transition = setOf(4, 5), firstSteadyRead = 7)
        assertEquals(listOf(RecorderStopReason.READ_INCOMPLETE, RecorderStopReason.READ_INCOMPLETE), h.tolerated)
        // The failing read did not return at once, so the loop paused instead of spinning.
        assertEquals(listOf(SETTLE_MS), h.waits)
        // The half frame still moved the stream on; the hardware positions stay in step with it.
        h.submitted.forEach { (read, startUs) -> assertEquals(hardwareStartUs(read), startUs) }
    }

    @Test
    fun an_input_reported_as_another_device_while_the_link_comes_up_does_not_end_the_reader() {
        val h = Harness()
        // After read 3 the platform reports another input for two re-checks, then the SCO input again.
        h.steps = normal(3) + Step(onRead = { h.inputId = OTHER_ID }) + normal(5)
        h.onWait = { count -> if (count == 2) h.inputId = SCO_ID }

        h.run(WINDOW_MS)

        assertCarriedThrough(h, before = listOf(1, 2), transition = setOf(3), firstSteadyRead = 5)
        assertEquals(listOf(SETTLE_MS, SETTLE_MS), h.waits)
        h.submitted.forEach { (read, startUs) -> assertEquals(hardwareStartUs(read), startUs) }
    }

    @Test
    fun a_failure_after_the_activation_window_ends_the_reader_with_its_reason() {
        val h = Harness()
        // A read error, but only after the window the reader was started for has passed.
        h.steps = normal(4) + Step(count = -6, onRead = { h.nowMs = WINDOW_MS + 1 }) + normal(3)

        h.run(WINDOW_MS)

        assertEquals(RecorderStopReason.READ_INCOMPLETE, h.endings.first().reason)
        assertEquals(emptyList<RecorderStopReason>(), h.tolerated)
        // Nothing is read after the ending failure.
        assertEquals(5, h.reads)
        assertEquals(listOf(1, 2, 3), h.submittedReads)
    }

    @Test
    fun a_failure_that_outlasts_the_transition_ends_the_reader_once_the_window_is_over() {
        val h = Harness()
        // Every read from read 4 on fails; each takes 400 ms of the window (plus the 50 ms pause).
        h.steps = normal(4) + List(8) { Step(count = -6, takesMs = 400L) }

        h.run(WINDOW_MS)

        val ending = h.endings.first()
        assertEquals(RecorderStopReason.READ_INCOMPLETE, ending.reason)
        assertTrue("ended only after the window", ending.atMs > WINDOW_MS)
        assertTrue("rode out the first failures", h.tolerated.isNotEmpty())
        assertTrue(h.tolerated.all { it == RecorderStopReason.READ_INCOMPLETE })
        assertTrue("stopped reading", h.reads < h.steps.size)
    }

    @Test
    fun a_stop_requested_during_a_transition_ends_the_loop_without_a_failure() {
        val h = Harness()
        h.steps = normal(3) + Step(count = -1, onRead = { h.stopped = true }) + normal(3)

        h.run(WINDOW_MS)

        assertEquals(emptyList<String>(), h.endings.map { it.failureType })
        assertEquals(4, h.reads)
    }

    private class StrictCase(
        val name: String,
        val steps: (Harness) -> List<Step>,
        val reason: String,
        val failureType: String,
    )

    @Test
    fun without_a_link_up_window_each_failed_check_ends_the_reader_with_its_reason_and_failure_type() {
        val cases = listOf(
            StrictCase("short read", { normal(4) + Step(count = 1000) + normal(2) },
                "READ_INCOMPLETE", "AudioRecord read returned 1000 bytes"),
            StrictCase("platform read error", { normal(4) + Step(count = -6) + normal(2) },
                "READ_INCOMPLETE", "AudioRecord read returned -6 bytes"),
            StrictCase("no timestamp", { normal(4) + Step(noTimestamp = true) + normal(2) },
                "TIMESTAMP_UNAVAILABLE", "AudioRecord timestamp unavailable"),
            StrictCase("position regression", { h -> normal(4) + Step(onRead = { h.hardwareOffset = -2048L }) + normal(2) },
                "TIMESTAMP_INVALID", "AudioRecord timestamp invalid"),
            StrictCase("future timestamp", { normal(4) + Step(futureTimestamp = true) + normal(2) },
                "TIMESTAMP_INVALID", "AudioRecord timestamp invalid"),
            StrictCase("input changed", { h -> normal(3) + Step(onRead = { h.inputId = OTHER_ID }) + normal(2) },
                "INPUT_CHANGED", "route-selection:AudioRecord input kind changed"),
            StrictCase("format changed",
                { h -> normal(3) + Step(onRead = { h.clientFormat = CapturePcmFormat(8_000, 1, 2) }) + normal(2) },
                "FORMAT_CHANGED", "AudioRecord client format changed"),
            StrictCase("silenced", { h -> normal(3) + Step(onRead = { h.silenced = true }) + normal(2) },
                "SILENCED", "AudioRecord was silenced by the platform"),
            StrictCase("sample rate", { h -> normal(4) + Step(onRead = { h.reportedSampleRate = 8_000 }) + normal(2) },
                "SAMPLE_RATE_CHANGED", "AudioRecord sample rate is 8000"),
            StrictCase("consumer refused", { h -> normal(4) + Step(onRead = { h.refuseSubmit = true }) + normal(2) },
                "SUBMIT_REFUSED", "native owner unavailable"),
            StrictCase("reader threw",
                { normal(4) + Step(onRead = { throw IllegalStateException("scripted") }) + normal(2) },
                "READER_EXCEPTION", "IllegalStateException"),
        )

        for (case in cases) {
            val h = Harness()
            h.steps = case.steps(h)
            h.run(windowMs = 0L)
            assertEquals(case.name, case.reason, h.endings.first().reason.name)
            assertEquals(case.name, case.failureType, h.endings.first().failureType)
            assertEquals(case.name, emptyList<RecorderStopReason>(), h.tolerated)
        }
    }

    @Test
    fun an_ending_failure_is_followed_by_the_reader_exit_report() {
        val h = Harness()
        h.steps = normal(4) + Step(noTimestamp = true) + normal(2)

        h.run(windowMs = 0L)

        assertEquals(
            listOf("TIMESTAMP_UNAVAILABLE", "READER_EXITED"),
            h.endings.map { it.reason.name },
        )
        assertEquals("native PCM reader exited", h.endings.last().failureType)
    }

    @Test
    fun a_reason_travels_as_its_lower_case_name() {
        assertEquals("timestamp_invalid", RecorderStopReason.TIMESTAMP_INVALID.wire)
        assertEquals("read_incomplete", RecorderStopReason.READ_INCOMPLETE.wire)
        assertEquals("clock_pacing_lost", RecorderStopReason.CLOCK_PACING_LOST.wire)
    }
}
