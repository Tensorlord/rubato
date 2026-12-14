package io.github.tensorlord.rubato

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/** Reads the first graph input's shape from a TFLite flatbuffer, as LiteRT reports it at load. */
private object TfliteInputShape {
    private class Reader(val bytes: ByteBuffer) {
        fun u16(at: Int) = bytes.getShort(at).toInt() and 0xFFFF
        fun i32(at: Int) = bytes.getInt(at)
        fun indirect(at: Int) = at + i32(at)

        /** Absolute position of a table field's value, or -1 when the field is absent. */
        fun field(table: Int, slot: Int): Int {
            val vtable = table - i32(table)
            if (4 + 2 * slot >= u16(vtable)) return -1
            val offset = u16(vtable + 4 + 2 * slot)
            return if (offset == 0) -1 else table + offset
        }

        fun vector(at: Int): Pair<Int, Int> {
            val start = indirect(at)
            return Pair(start + 4, i32(start))
        }
    }

    fun of(resource: String): IntArray {
        val stream = TfliteInputShape::class.java.getResourceAsStream("/classifier-fixtures/$resource")
            ?: error("missing fixture $resource")
        val data = stream.use { it.readBytes() }
        val reader = Reader(ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN))
        check(String(data, 4, 4) == "TFL3") { "not a TFLite file" }
        val model = reader.indirect(0)
        val (subgraphs, _) = reader.vector(reader.field(model, 2))
        val subgraph = reader.indirect(subgraphs)
        val (inputs, _) = reader.vector(reader.field(subgraph, 1))
        val inputIndex = reader.i32(inputs)
        val (tensors, _) = reader.vector(reader.field(subgraph, 0))
        val tensor = reader.indirect(tensors + 4 * inputIndex)
        val (shape, rank) = reader.vector(reader.field(tensor, 0))
        return IntArray(rank) { reader.i32(shape + 4 * it) }
    }
}

class OpenWakeWordClassifierWindowTest {
    private fun feature(index: Int) = FloatArray(96) { index * 1000f + it }

    private fun expectedWindow(firstIndex: Int, count: Int): FloatArray {
        val out = FloatArray(count * 96)
        for (i in 0 until count) feature(firstIndex + i).copyInto(out, i * 96)
        return out
    }

    @Test
    fun sixteenAndTwentyFiveWindowFixturesDeclareTheirWindowCount() {
        assertArrayEquals(intArrayOf(1, 16, 96), TfliteInputShape.of("classifier-16-windows.tflite"))
        assertArrayEquals(intArrayOf(1, 25, 96), TfliteInputShape.of("classifier-25-windows.tflite"))

        val sixteen = OpenWakeWordClassifierGeometry.fromInputShape(TfliteInputShape.of("classifier-16-windows.tflite"))
        val twentyFive = OpenWakeWordClassifierGeometry.fromInputShape(TfliteInputShape.of("classifier-25-windows.tflite"))

        assertEquals(OpenWakeWordClassifierGeometry(16, 96), sixteen)
        assertEquals(OpenWakeWordClassifierGeometry(25, 96), twentyFive)
        assertEquals(25 * 96, twentyFive!!.inputElements)
    }

    @Test
    fun refusesInputsThatAreNotOneByWindowsByNinetySix() {
        val refused = listOf(
            intArrayOf(1, 16, 95),
            intArrayOf(1, 16, 97),
            intArrayOf(16, 96),
            intArrayOf(1, 16, 96, 1),
            intArrayOf(2, 16, 96),
            intArrayOf(1, 0, 96),
            intArrayOf(1, -1, 96),
            intArrayOf(1, OpenWakeWordClassifierGeometry.FEATURE_HISTORY_CAPACITY + 1, 96),
            intArrayOf(),
        )
        refused.forEach { shape ->
            assertNull("shape ${shape.toList()} must be refused", OpenWakeWordClassifierGeometry.fromInputShape(shape))
        }
        assertNotNull(
            OpenWakeWordClassifierGeometry.fromInputShape(
                intArrayOf(1, OpenWakeWordClassifierGeometry.FEATURE_HISTORY_CAPACITY, 96),
            ),
        )
    }

    @Test
    fun geometryAcceptsOnlyItsOwnInputShape() {
        val geometry = OpenWakeWordClassifierGeometry(25, 96)

        assertTrue(geometry.acceptsInputShape(intArrayOf(1, 25, 96)))
        assertFalse(geometry.acceptsInputShape(intArrayOf(1, 16, 96)))
    }

    @Test
    fun classifierIsFedExactlyTheLastTwentyFiveFeaturesInOrder() {
        val history = OpenWakeWordFeatureHistory()
        val input = FloatArray(25 * 96)

        for (index in 0 until 140) {
            history.push(feature(index))
            if (index >= 30) {
                history.copyLast(25, input)
                assertArrayEquals("after push $index", expectedWindow(index - 24, 25), input, 0f)
            }
        }
    }

    @Test
    fun windowBeforeEnoughFeaturesArePushedIsZeroSeededOldestFirst() {
        val history = OpenWakeWordFeatureHistory()
        val input = FloatArray(25 * 96)
        history.push(feature(1))
        history.push(feature(2))

        history.copyLast(25, input)

        val expected = FloatArray(25 * 96)
        feature(1).copyInto(expected, 23 * 96)
        feature(2).copyInto(expected, 24 * 96)
        assertArrayEquals(expected, input, 0f)
    }

    @Test
    fun sixteenWindowSliceMatchesTheFormerDequeBasedSlice() {
        // Oracle: the arithmetic the runtime used before the window count became dynamic.
        val former = java.util.ArrayDeque<FloatArray>()
        repeat(120) { former.addLast(FloatArray(96)) }
        val history = OpenWakeWordFeatureHistory()
        val input = FloatArray(16 * 96)

        for (index in 0 until 300) {
            former.addLast(feature(index))
            while (former.size > 120) former.removeFirst()
            val formerInput = FloatArray(16 * 96)
            former.toList().takeLast(16).forEachIndexed { i, item -> item.copyInto(formerInput, i * 96) }

            history.push(feature(index))
            history.copyLast(16, input)

            assertArrayEquals("after push $index", formerInput, input, 0f)
        }
    }

    @Test
    fun clearRestoresTheZeroSeed() {
        val history = OpenWakeWordFeatureHistory()
        val input = FloatArray(16 * 96) { 7f }
        repeat(50) { history.push(feature(it + 1)) }

        history.clear()
        history.copyLast(16, input)

        assertArrayEquals(FloatArray(16 * 96), input, 0f)
    }

    @Test
    fun historyRefusesAMismatchedVectorOrDestination() {
        val history = OpenWakeWordFeatureHistory()
        try {
            history.push(FloatArray(95))
            fail("a vector that is not 96 values must be refused")
        } catch (_: IllegalArgumentException) {
        }
        try {
            history.copyLast(25, FloatArray(16 * 96))
            fail("a destination of the wrong size must be refused")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun firstRealEmbeddingStepFollowsTheMelRowCount() {
        // Independent bookkeeping: 76 mel rows are needed; step 0 adds 5 rows, each later step 8.
        var rows = 0
        var step = 0
        rows += 5
        while (rows < 76) {
            step++
            rows += 8
        }

        assertEquals(step.toLong(), OpenWakeWordWarmupPolicy.firstRealEmbeddingStep)
        assertEquals(9L, OpenWakeWordWarmupPolicy.firstRealEmbeddingStep)
    }

    @Test
    fun minimumWarmupStepsAre24ForSixteenWindowsAnd33ForTwentyFive() {
        assertEquals(24L, OpenWakeWordWarmupPolicy.minimumWarmupSteps(16))
        assertEquals(33L, OpenWakeWordWarmupPolicy.minimumWarmupSteps(25))
    }

    private fun manifest(warmupSteps: Long) = PersonalWakeWordConfiguration.parse(
        mapOf(
            "schema" to "personal-wake-word-runtime",
            "version" to 2,
            "modelVersion" to "1.4.2",
            "melAsset" to "assets/models/personal/mel.tflite",
            "embeddingAsset" to "assets/models/personal/embedding.tflite",
            "classifierAsset" to "assets/models/personal/classifier.tflite",
            "threshold" to 0.5,
            "warmupSteps" to warmupSteps,
            "cooldownSamples" to 16_000L,
        ),
    )

    @Test
    fun manifestWarmupBelowTheMinimumReportsAShortfallInsteadOfRefusing() {
        val windows25 = OpenWakeWordClassifierGeometry(25, 96)
        val windows16 = OpenWakeWordClassifierGeometry(16, 96)
        assertEquals(0L, manifest(33L).warmupShortfall(windows25))
        assertEquals(0L, manifest(24L).warmupShortfall(windows16))
        assertEquals(0L, manifest(100L).warmupShortfall(windows25))
        assertEquals(1L, manifest(32L).warmupShortfall(windows25))
        assertEquals(1L, manifest(23L).warmupShortfall(windows16))
        assertEquals(15L, manifest(9L).warmupShortfall(windows16))
        assertEquals(33L, manifest(0L).warmupShortfall(windows25))
    }
}
