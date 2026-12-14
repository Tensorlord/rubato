package io.github.tensorlord.rubato

import java.io.ByteArrayOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private const val FRAME_SAMPLES = 512

/** Frame `index` of a stream whose sample at position p is `p % 30000 - 15000`. */
private fun streamFrame(index: Int): ShortArray =
    ShortArray(FRAME_SAMPLES) { ((index * FRAME_SAMPLES + it) % 30_000 - 15_000).toShort() }

/**
 * Bytes the calling thread has allocated so far, from the JVM's thread bean. It is reached by
 * reflection because the unit-test compile classpath is android.jar only; the test JVM has it.
 */
private fun threadAllocatedBytes(): () -> Long {
    val factory = Class.forName("java.lang.management.ManagementFactory")
    val bean = factory.getMethod("getThreadMXBean").invoke(null)
    val read = Class.forName("com.sun.management.ThreadMXBean")
        .getMethod("getThreadAllocatedBytes", Long::class.javaPrimitiveType)
    val threadId = Thread.currentThread().id
    return { read.invoke(bean, threadId) as Long }
}

private fun session(seconds: Int) = WakeStreamCaptureSession(
    WakeStreamCaptureRequest(seconds),
    generation = 1L,
    wallClockMs = { 0L },
)

class WakeStreamCaptureBufferTest {
    @Test
    fun aRequestOfNSecondsYieldsExactlyNTimesSixteenThousandSamples() {
        val capture = session(seconds = 3)

        // 48,000 samples is 93.75 frames of 512: the last frame is cut.
        var index = 0
        while (capture.reason == null) {
            capture.appendFrame(index * FRAME_SAMPLES.toLong(), streamFrame(index), captureStartUs = 0L)
            index++
        }

        assertEquals(3 * 16_000, capture.buffer.size)
        assertEquals(WakeStreamStopReason.FULL, capture.reason)
        assertEquals(94, index)
    }

    @Test
    fun theRecordedSamplesAreTheDeliveredSamplesInOrderLittleEndian() {
        val capture = session(seconds = 1)
        // The recording starts at frame 4 of the stream, not at its beginning.
        var index = 4
        while (capture.reason == null) {
            capture.appendFrame(index * FRAME_SAMPLES.toLong(), streamFrame(index), captureStartUs = 0L)
            index++
        }

        val written = ByteArrayOutputStream().also { capture.buffer.writeTo(it) }.toByteArray()

        val expected = ByteArray(16_000 * 2)
        for (position in 0 until 16_000) {
            val value = ((4 * FRAME_SAMPLES + position) % 30_000 - 15_000)
            expected[position * 2] = (value and 0xff).toByte()
            expected[position * 2 + 1] = ((value shr 8) and 0xff).toByte()
        }
        assertArrayEquals(expected, written)
        assertEquals(4L * FRAME_SAMPLES, capture.firstSampleStreamIndex)
    }

    @Test
    fun stoppingBeforeTheBufferIsFullKeepsWhatWasCaptured() {
        val capture = session(seconds = 10)
        repeat(5) { capture.appendFrame(it * FRAME_SAMPLES.toLong(), streamFrame(it), captureStartUs = 0L) }

        capture.finish(WakeStreamStopReason.STOPPED)
        // A frame arriving after the stop is not recorded.
        capture.appendFrame(5L * FRAME_SAMPLES, streamFrame(5), captureStartUs = 0L)

        assertEquals(5 * FRAME_SAMPLES, capture.buffer.size)
        assertEquals(WakeStreamStopReason.STOPPED, capture.reason)
        assertFalse(capture.buffer.isFull)
    }

    @Test
    fun theFirstStopReasonWins() {
        val capture = session(seconds = 1)

        capture.finish(WakeStreamStopReason.STOPPED)
        capture.finish(WakeStreamStopReason.FULL)

        assertEquals(WakeStreamStopReason.STOPPED, capture.reason)
    }

    @Test
    fun readingFramesOnTheCaptureThreadAllocatesNothing() {
        val allocatedBytes = threadAllocatedBytes()
        val frames = 6_000
        val capture = WakeStreamCaptureSession(
            WakeStreamCaptureRequest(WakeStreamCaptureRequest.MAX_SECONDS),
            generation = 1L,
            wallClockMs = { 0L },
        )
        val frame = streamFrame(0)
        // The first frames warm the JIT and set the session's start fields.
        repeat(2_000) { capture.appendFrame(it * FRAME_SAMPLES.toLong(), frame, captureStartUs = 0L) }

        val before = allocatedBytes()
        for (index in 0 until frames) {
            capture.appendFrame((2_000L + index) * FRAME_SAMPLES, frame, captureStartUs = 0L)
        }
        val allocated = allocatedBytes() - before

        assertTrue("allocated $allocated bytes over $frames frames", allocated < ALLOCATION_NOISE_BYTES)
        assertEquals(2_000 + frames, capture.buffer.size / FRAME_SAMPLES)
    }

    private companion object {
        /** Thread bookkeeping of the measurement itself; a per-frame allocation would be hundreds of kilobytes. */
        const val ALLOCATION_NOISE_BYTES = 4_096L
    }
}
