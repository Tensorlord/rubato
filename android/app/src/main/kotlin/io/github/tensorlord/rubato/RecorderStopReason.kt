package io.github.tensorlord.rubato

/**
 * Why a recorder reader stopped by itself: a closed set of program-own checks. Only the constant
 * name leaves the reader (no text, audio, address or device identifier); [wire] is that name in
 * lower case, as the PCM transport carries it and the voice log line prints it.
 */
internal enum class RecorderStopReason {
    /** Startup was refused: input selection or input verification failed. */
    START_REJECTED,

    /** Startup threw before the reader began. */
    START_FAILED,

    /** A blocking read returned fewer bytes than a frame, or a negative platform error. */
    READ_INCOMPLETE,
    FRAME_POSITION_OVERFLOW,

    /** The recorder's observed input is no longer the one requested. */
    INPUT_CHANGED,

    /** The recording's client format is no longer the expected one. */
    FORMAT_CHANGED,

    /** The platform silenced the recorder. */
    SILENCED,
    SAMPLE_RATE_CHANGED,
    TIMESTAMP_UNAVAILABLE,

    /** The hardware timestamp failed validation (range, regression or origin order). */
    TIMESTAMP_INVALID,
    TIMESTAMP_OVERFLOW,

    /** The frames read drifted from the monotonic clock: audio went missing or was replayed. */
    CLOCK_PACING_LOST,

    /** The native consumer refused a frame. */
    SUBMIT_REFUSED,

    /** The read loop threw. */
    READER_EXCEPTION,

    /** The reader ended without naming a check. */
    READER_EXITED,
    ;

    val wire: String get() = name.lowercase()
}
