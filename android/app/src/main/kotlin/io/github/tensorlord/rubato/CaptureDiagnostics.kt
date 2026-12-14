package io.github.tensorlord.rubato

import kotlin.math.abs

/**
 * Numeric account of one reader: how many reads were taken and where their capture time came from,
 * which timestamp comparisons rejected the hardware, the numbers of the last rejection (keys
 * prefixed `last_rej_`, a snapshot of that moment and not of the end), the drift of the frames read
 * against the clock, the position the reader ended at (`end_pos`) and what the audio read held
 * (`zero_frames`, `peak`). [text] is a closed sequence of `key=integer` pairs
 * (lower-case and underscore keys, signed integer values, at most [MAX_PAIRS]); it carries no audio,
 * address, device identifier or free text, so it can travel in a log line.
 */
internal class CaptureDiagnostics {
    private var fullReads = 0L
    private var hardwareOrigins = 0L
    private var clockOrigins = 0L
    private var firstRejectedRead = 0L
    private val rejections = LongArray(TimestampCheck.values().size)
    private var lastRejection: List<Pair<String, Long>> = emptyList()
    private var hasPacing = false
    private var lagUs = 0L
    private var maxLagUs = 0L
    private var endPosition = 0L
    private var zeroFrames = 0L
    private var peak = 0

    fun fullRead() {
        fullReads++
    }

    fun hardwareOrigin() {
        hardwareOrigins++
    }

    fun clockOrigin() {
        clockOrigins++
    }

    /** The position of the next frame to read, on the counting of the hardware timestamp. */
    fun position(framePosition: Long) {
        endPosition = framePosition
    }

    /** Counts the content of one full read: an all-zero frame and the largest magnitude. */
    fun content(samples: ShortArray) {
        var framePeak = 0
        for (sample in samples) {
            val magnitude = abs(sample.toInt())
            if (magnitude > framePeak) framePeak = magnitude
        }
        if (framePeak == 0) zeroFrames++
        if (framePeak > peak) peak = framePeak
    }

    /** The frames read minus the clock, as microseconds the clock is ahead (positive) or behind. */
    fun pacing(lagUs: Long) {
        hasPacing = true
        this.lagUs = lagUs
        if (abs(lagUs) > abs(maxLagUs)) maxLagUs = lagUs
    }

    /**
     * Counts a rejected hardware timestamp and keeps its numbers; true for the first of this reader.
     * [previous] and [previousOriginUs] are the last accepted ones. A null [timestamp] is an unavailable one.
     */
    fun rejected(
        check: TimestampCheck,
        timestamp: CapturePcmTimestamp?,
        firstReadFramePosition: Long,
        nowNanoTime: Long,
        previous: CapturePcmTimestamp?,
        originUs: Long?,
        previousOriginUs: Long?,
    ): Boolean {
        val first = firstRejectedRead == 0L
        rejections[check.ordinal]++
        if (first) firstRejectedRead = fullReads
        val numbers = mutableListOf<Pair<String, Long>>()
        if (timestamp != null) {
            numbers += "last_rej_pos" to timestamp.framePosition
            numbers += "last_rej_read" to firstReadFramePosition
            numbers += "last_rej_ahead" to timestamp.framePosition - firstReadFramePosition
            numbers += "last_rej_age_ns" to nowNanoTime - timestamp.nanoTime
            if (previous != null) {
                numbers += "last_rej_d_pos" to timestamp.framePosition - previous.framePosition
                numbers += "last_rej_d_ns" to timestamp.nanoTime - previous.nanoTime
            }
        }
        if (originUs != null && previousOriginUs != null) numbers += "last_rej_d_org" to originUs - previousOriginUs
        lastRejection = numbers
        return first
    }

    fun text(): String {
        val pairs = mutableListOf("reads" to fullReads, "hw_ok" to hardwareOrigins, "clock" to clockOrigins)
        for (check in TimestampCheck.values()) {
            val count = rejections[check.ordinal]
            if (count > 0) pairs += "rej_${check.key}" to count
        }
        if (firstRejectedRead > 0) pairs += "first_bad" to firstRejectedRead
        pairs += lastRejection
        if (hasPacing) {
            pairs += "lag_us" to lagUs
            pairs += "max_lag_us" to maxLagUs
        }
        pairs += "end_pos" to endPosition
        pairs += "zero_frames" to zeroFrames
        pairs += "peak" to peak.toLong()
        return pairs.joinToString(" ") { "${it.first}=${it.second}" }
    }

    companion object {
        /**
         * Upper bound of the pairs [text] can hold: the counters (3), every rejection key (8), `first_bad`,
         * the last rejection's numbers (7), the drift (2), `end_pos` and the two content counters are 24;
         * the rest is headroom. The Dart metrics grammar (`android_pcm_stream.dart`) and the evidence
         * tool's grammar carry the same bound.
         */
        const val MAX_PAIRS = 28
    }
}
