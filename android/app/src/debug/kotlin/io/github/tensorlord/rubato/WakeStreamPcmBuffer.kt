package io.github.tensorlord.rubato

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Fixed-capacity PCM16 store filled on the audio capture thread. The array is
 * allocated once; [append] only copies, so it neither allocates nor blocks.
 * One thread appends; another reads after the owning session has finished,
 * which the session's latch orders.
 */
internal class WakeStreamPcmBuffer(val capacitySamples: Int) {
    private val samples = ShortArray(capacitySamples)

    @Volatile
    var size: Int = 0
        private set

    val isFull: Boolean get() = size == capacitySamples

    /** Copies at most the remaining room; returns the number of samples taken. */
    fun append(source: ShortArray, count: Int = source.size): Int {
        val taken = minOf(count, capacitySamples - size)
        System.arraycopy(source, 0, samples, size, taken)
        size += taken
        return taken
    }

    /** Writes the captured samples as little-endian PCM16 through [chunk]-sized reads. */
    fun writeTo(out: OutputStream, chunk: ByteArray = ByteArray(WRITE_CHUNK_BYTES)) {
        val bytes = ByteBuffer.wrap(chunk).order(ByteOrder.LITTLE_ENDIAN)
        val perChunk = chunk.size / 2
        var offset = 0
        val total = size
        while (offset < total) {
            val count = minOf(perChunk, total - offset)
            bytes.clear()
            for (index in 0 until count) bytes.putShort(samples[offset + index])
            out.write(chunk, 0, count * 2)
            offset += count
        }
    }

    companion object {
        private const val WRITE_CHUNK_BYTES = 8192
    }
}
