package io.github.tensorlord.rubato

import kotlin.math.abs

/** The platform recorder as the read loop sees it. */
internal interface CapturePcmSource {
    /** Blocking read into [buffer]: the byte count, or a negative platform error. */
    fun read(buffer: ByteArray): Int

    val sampleRate: Int

    /** Latest hardware timestamp on the monotonic timebase; null when the platform has none. */
    fun timestamp(): CapturePcmTimestamp?
}

internal data class CapturePcmTimestamp(val framePosition: Long, val nanoTime: Long)

/** Route and recording-configuration observation each batch is validated against. */
internal interface CaptureObservation {
    fun revision(): Long
    fun snapshot(): CaptureRecordingSnapshot

    /** Null means a callback or fresh snapshot invalidated the whole read. */
    fun submitIfStable(expectedRevision: Long, expected: CaptureRecordingSnapshot, submit: () -> Boolean): Boolean?

    fun waitForChange(maxWaitMs: Long)
}

/**
 * A recorder for the headset link starts before the link is live, so the platform re-routes and may
 * restart its input stream while the reader runs. For [windowMs] after construction the reader rides
 * out the input and read checks such a transition can trip; afterwards, and always for a window of
 * zero, every failed check ends the reader.
 */
internal class LinkUpTolerance(private val windowMs: Long, private val clockMs: () -> Long) {
    private val startedMs = clockMs()

    fun applies(): Boolean = clockMs() - startedMs < windowMs
}

/** What a batch's capture time and the reader's liveness rest on. */
internal enum class CaptureTimestampPolicy {
    /** The hardware timestamp must validate for every admitted batch; a rejection ends the reader. */
    HARDWARE_REQUIRED,

    /**
     * A hardware timestamp that fails validation is replaced for that batch by the monotonic clock
     * (read time minus the frame's duration), and the reader's liveness is proved by the pacing of the
     * frames read against that clock instead.
     */
    HARDWARE_OR_CLOCK,
}

/**
 * The fixed-size PCM read loop of a routed recorder: admission against the observed input and
 * format, blocking reads, capture times and the hand-over to the native consumer. A batch that
 * spans a transition is discarded; a failed check ends the reader with its [RecorderStopReason],
 * unless [tolerance] applies and the check is one a link-up can trip. [fail] runs for every ending
 * check (with the numeric [diagnosticsText] of that moment), [tolerated] for every check ridden out.
 */
internal class CaptureReadLoop(
    private val source: CapturePcmSource,
    private val observation: CaptureObservation,
    private val verifier: CaptureAdmissionVerifier,
    private val expectedSampleRate: Int,
    private val clockOffsetUs: Long,
    private val tolerance: LinkUpTolerance,
    private val timestamps: CaptureTimestampPolicy,
    private val settleWaitMs: Long,
    private val awaitSlot: () -> Boolean,
    private val isActive: () -> Boolean,
    private val submit: (ShortArray, Long) -> Boolean,
    private val onVerification: (InputKindVerification) -> Unit,
    private val fail: (RecorderStopReason, String, String) -> Unit,
    private val tolerated: (RecorderStopReason) -> Unit,
    /** Runs once, with the diagnostics, at the first hardware timestamp replaced by the clock. */
    private val onFirstClockOrigin: (String) -> Unit,
    private val nowNanoTime: () -> Long,
) {
    private val batchGate = CaptureBatchGate(verifier)
    private val diagnostics = CaptureDiagnostics()

    /** The numeric diagnostics of this reader so far (see [CaptureDiagnostics]). */
    fun diagnosticsText(): String = diagnostics.text()

    fun run() {
        val bytes = ByteArray(FRAME_BYTES)
        val frameUs = FRAME_SAMPLES * MICROS_PER_SECOND / expectedSampleRate
        // Position of the next frame to read, on the counting of the hardware timestamp.
        var readFramePosition = 0L
        var previousTimestamp: CapturePcmTimestamp? = null
        var previousOriginUs: Long? = null
        // The clock reading at which the frames read so far would have been captured in real time.
        var paceStartNano = nowNanoTime()
        try {
            reading@ while (isActive()) {
                if (!awaitSlot()) return
                val ticket = CaptureReadTicket(observation.revision(), observation.snapshot())
                val admission = verifier.assess(ticket.snapshot)
                if (admission == CaptureAdmission.WRONG_INPUT && rideOut(RecorderStopReason.INPUT_CHANGED, pause = true)) {
                    continue@reading
                }
                if (failAdmission(admission)) return
                val firstReadFramePosition = readFramePosition
                val count = source.read(bytes)
                if (count != FRAME_BYTES) {
                    if (rideOut(RecorderStopReason.READ_INCOMPLETE, pause = count <= 0)) {
                        // The part that was read still moved the stream on.
                        if (count > 0) readFramePosition += count / BYTES_PER_SAMPLE
                        diagnostics.position(readFramePosition)
                        continue@reading
                    }
                    end(RecorderStopReason.READ_INCOMPLETE, "AudioRecord read returned $count bytes")
                    return
                }
                try {
                    readFramePosition = Math.addExact(readFramePosition, FRAME_SAMPLES.toLong())
                } catch (_: ArithmeticException) {
                    end(RecorderStopReason.FRAME_POSITION_OVERFLOW, "AudioRecord frame position overflow")
                    return
                }
                diagnostics.position(readFramePosition)
                diagnostics.fullRead()
                if (timestamps == CaptureTimestampPolicy.HARDWARE_OR_CLOCK) {
                    val pacingNano = nowNanoTime()
                    val framesUs = readFramePosition * MICROS_PER_SECOND / expectedSampleRate
                    val lagUs = (pacingNano - paceStartNano) / NANOS_PER_MICRO - framesUs
                    diagnostics.pacing(lagUs)
                    if (tolerance.applies()) {
                        // Inside the link-up window gaps and restarts are expected: count afresh from here.
                        paceStartNano = pacingNano - framesUs * NANOS_PER_MICRO
                    } else if (abs(lagUs) > MAX_PACING_DRIFT_US) {
                        end(RecorderStopReason.CLOCK_PACING_LOST, "AudioRecord frames drifted from the clock")
                        return
                    }
                }
                val after = observation.snapshot()
                when (batchGate.finish(ticket, observation.revision(), after)) {
                    CaptureBatchDecision.DISCARD -> continue@reading
                    CaptureBatchDecision.REJECT_INPUT -> {
                        if (rideOut(RecorderStopReason.INPUT_CHANGED, pause = false)) continue@reading
                        failAdmission(CaptureAdmission.WRONG_INPUT)
                        return
                    }
                    CaptureBatchDecision.REJECT_FORMAT -> { failAdmission(CaptureAdmission.WRONG_FORMAT); return }
                    CaptureBatchDecision.REJECT_SILENCED -> { failAdmission(CaptureAdmission.SILENCED); return }
                    CaptureBatchDecision.ADMIT_VERIFIED -> onVerification(InputKindVerification.VERIFIED)
                    CaptureBatchDecision.ADMIT_UNVERIFIED -> onVerification(InputKindVerification.UNVERIFIABLE)
                }
                val sampleRate = source.sampleRate
                if (sampleRate != expectedSampleRate) {
                    end(RecorderStopReason.SAMPLE_RATE_CHANGED, "AudioRecord sample rate is $sampleRate")
                    return
                }
                val timestamp = source.timestamp()
                val nowNano = nowNanoTime()
                val assessment = if (timestamp == null) {
                    TimestampAssessment.Rejected(TimestampCheck.UNAVAILABLE)
                } else {
                    OpenWakeWordAudioTimestampOrigin.assessFirstFrame(
                        timestamp.framePosition,
                        timestamp.nanoTime,
                        firstReadFramePosition,
                        sampleRate,
                        clockOffsetUs,
                        nowNano,
                        previousTimestamp?.framePosition,
                        previousOriginUs,
                    )
                }
                val captureStartUs: Long
                when (assessment) {
                    is TimestampAssessment.Accepted -> {
                        captureStartUs = assessment.originUs
                        diagnostics.hardwareOrigin()
                    }
                    is TimestampAssessment.Rejected -> {
                        val first = diagnostics.rejected(
                            assessment.check, timestamp, firstReadFramePosition, nowNano,
                            previousTimestamp, assessment.originUs, previousOriginUs,
                        )
                        if (timestamps == CaptureTimestampPolicy.HARDWARE_REQUIRED) {
                            end(timestampStopReason(assessment.check), timestampFailureType(assessment.check))
                            return
                        }
                        // The frame just returned ended no later than now; the unread backlog it may
                        // have waited in only makes this origin late, never early.
                        captureStartUs = nowNano / NANOS_PER_MICRO + clockOffsetUs - frameUs
                        diagnostics.clockOrigin()
                        if (first) onFirstClockOrigin(diagnostics.text())
                        // The next hardware timestamp is judged on its own, not against a history that failed.
                        previousTimestamp = null
                        previousOriginUs = null
                    }
                }
                val samples = ShortArray(FRAME_SAMPLES)
                for (index in samples.indices) {
                    val low = bytes[index * 2].toInt() and 0xff
                    val high = bytes[index * 2 + 1].toInt()
                    samples[index] = ((high shl 8) or low).toShort()
                }
                diagnostics.content(samples)
                val submitted = observation.submitIfStable(ticket.revision, after) {
                    submit(samples, captureStartUs)
                }
                if (submitted == null) {
                    batchGate.discardAfterTransition()
                    continue@reading
                }
                if (!submitted) {
                    if (isActive()) end(RecorderStopReason.SUBMIT_REFUSED, "native owner unavailable")
                    return
                }
                if (assessment is TimestampAssessment.Accepted) {
                    previousTimestamp = timestamp
                    previousOriginUs = captureStartUs
                }
            }
        } catch (error: Throwable) {
            if (isActive()) end(RecorderStopReason.READER_EXCEPTION, error::class.java.simpleName)
        } finally {
            // The watcher joins this thread before releasing the recorder.
            if (isActive()) end(RecorderStopReason.READER_EXITED, "native PCM reader exited")
        }
    }

    /** Reports the ending check with the diagnostics of this moment. */
    private fun end(reason: RecorderStopReason, failureType: String) = fail(reason, failureType, diagnostics.text())

    /**
     * Rides out a check a link-up can trip: the batch is dropped and the next verified one is
     * discarded as well. Returns false when the tolerance is over and the check ends the reader.
     */
    private fun rideOut(reason: RecorderStopReason, pause: Boolean): Boolean {
        if (!tolerance.applies()) return false
        tolerated(reason)
        batchGate.discardAfterTransition()
        // A failure that does not block would otherwise spin; a route callback ends the pause early.
        if (pause) observation.waitForChange(settleWaitMs)
        return true
    }

    /** Reports an admission that ends the reader; true when it did. */
    private fun failAdmission(admission: CaptureAdmission): Boolean = when (admission) {
        CaptureAdmission.WRONG_INPUT -> {
            end(RecorderStopReason.INPUT_CHANGED, ROUTE_SELECTION_FAILURE_PREFIX + "AudioRecord input kind changed")
            true
        }
        CaptureAdmission.WRONG_FORMAT -> {
            end(RecorderStopReason.FORMAT_CHANGED, "AudioRecord client format changed")
            true
        }
        CaptureAdmission.SILENCED -> {
            end(RecorderStopReason.SILENCED, RoutedAudioRecord.SILENCED_FAILURE)
            true
        }
        else -> false
    }

    private fun timestampStopReason(check: TimestampCheck): RecorderStopReason = when (check) {
        TimestampCheck.UNAVAILABLE -> RecorderStopReason.TIMESTAMP_UNAVAILABLE
        TimestampCheck.OVERFLOW -> RecorderStopReason.TIMESTAMP_OVERFLOW
        else -> RecorderStopReason.TIMESTAMP_INVALID
    }

    private fun timestampFailureType(check: TimestampCheck): String = when (check) {
        TimestampCheck.UNAVAILABLE -> "AudioRecord timestamp unavailable"
        TimestampCheck.OVERFLOW -> "AudioRecord timestamp overflow"
        else -> "AudioRecord timestamp invalid"
    }

    companion object {
        const val FRAME_SAMPLES = 512
        private const val BYTES_PER_SAMPLE = 2
        const val FRAME_BYTES = FRAME_SAMPLES * BYTES_PER_SAMPLE
        private const val MICROS_PER_SECOND = 1_000_000L
        private const val NANOS_PER_MICRO = 1_000L

        /**
         * How far the frames read may drift from the monotonic clock once the link-up window is over:
         * a longer gap is audio that went missing (stream stalled or dropped), a longer lead is audio
         * replayed faster than it was captured. A healthy blocking read stays within a buffer or two.
         */
        const val MAX_PACING_DRIFT_US = 1_000_000L
    }
}
