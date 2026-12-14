package io.github.tensorlord.rubato

import android.content.Context

/**
 * Release and profile builds: the wake stream is never observed. The debug
 * source set holds the only implementation; this file only keeps the call
 * sites in the shared capture code compiling.
 */
internal object WakeStreamTap {
    fun captureStarted(
        context: Context,
        generation: Long,
        recorder: () -> android.media.AudioRecord?,
    ) = Unit

    fun frame(generation: Long, samples: ShortArray, captureStartUs: Long) = Unit

    fun frameScored(
        generation: Long,
        frameSamples: Int,
        pendingSamples: Int,
        records: List<ScoreRecord>,
    ): List<ScoreRecord> = records

    fun captureStopped() = Unit
}
