package io.github.tensorlord.rubato

/**
 * Numeric account of the frames one command attempt received from its recorder, split at Connected:
 * how long the link took to come up, how many all-zero frames came before and after Connected and the
 * longest run of consecutive all-zero frames of the attempt (it may span Connected). A frame is the
 * array one read handed to the session; it is all-zero when no sample in it differs from 0.
 *
 * The counts say whether data flowed; they never rest on how loud the data was. [summary] is a closed
 * sequence of `key=integer` pairs, so it can travel in a log line (no audio, no address, no free text).
 *
 * Frames are counted on the reader thread; [connected] runs on the route executor. The summary is read
 * after the reader exited.
 */
internal class CommandFrameAccount(private val requestedAtMs: Long) {
    @Volatile private var connectedAtMs = NOT_CONNECTED
    private var zeroBeforeConnected = 0L
    private var zeroAfterConnected = 0L
    private var framesAfterConnected = 0L
    private var zeroRun = 0L
    private var maxZeroRun = 0L

    /** The session entered Connected at [atMs] (the session's monotonic milliseconds); the first call counts. */
    fun connected(atMs: Long) {
        if (connectedAtMs == NOT_CONNECTED) connectedAtMs = atMs
    }

    /** Milliseconds from the request call to Connected; -1 when the attempt never connected. */
    fun requestToConnectedMs(): Long = if (connectedAtMs == NOT_CONNECTED) -1L else connectedAtMs - requestedAtMs

    /** Milliseconds from Connected to [nowMs]; only meaningful once Connected was reached. */
    fun sinceConnectedMs(nowMs: Long): Long = nowMs - connectedAtMs

    /** Counts one frame; [hasData] is whether it holds a non-zero sample, [afterConnected] the session state it met. */
    fun frame(hasData: Boolean, afterConnected: Boolean) {
        if (afterConnected) framesAfterConnected++
        if (hasData) {
            zeroRun = 0L
            return
        }
        if (afterConnected) zeroAfterConnected++ else zeroBeforeConnected++
        zeroRun++
        if (zeroRun > maxZeroRun) maxZeroRun = zeroRun
    }

    /** `ms_req_connected` is -1 when the attempt never connected. */
    fun summary(): String =
        "ms_req_connected=${requestToConnectedMs()} zero_before_connected=$zeroBeforeConnected " +
            "zero_after_connected=$zeroAfterConnected max_zero_run=$maxZeroRun " +
            "frames_after_connected=$framesAfterConnected"

    companion object {
        private const val NOT_CONNECTED = Long.MIN_VALUE

        /** True when the frame holds at least one sample other than 0: data flows. */
        fun holdsData(samples: ShortArray): Boolean = samples.any { it.toInt() != 0 }
    }
}
