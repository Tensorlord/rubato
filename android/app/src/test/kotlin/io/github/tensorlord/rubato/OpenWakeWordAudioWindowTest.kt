package io.github.tensorlord.rubato

import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class OpenWakeWordAudioWindowTest {
    private val step = OpenWakeWordFrontendGeometry.STEP_SAMPLES
    private val first = OpenWakeWordFrontendGeometry.FIRST_INPUT_SAMPLES
    private val steady = OpenWakeWordFrontendGeometry.STEADY_INPUT_SAMPLES

    /** Distinct sample values, so any shifted or stale window differs from the expectation. */
    private fun pcm(count: Int, offset: Int = 0) =
        ShortArray(count) { ((it + offset) * 3 - 20_000).toShort() }

    private fun floatsOf(input: ShortArray, from: Int, to: Int) =
        FloatArray(to - from) { input[from + it].toFloat() }

    /** Feeds [input] in frames of [frame] samples and returns the mel input of every completed step. */
    private fun melInputsFor(window: OpenWakeWordAudioWindow, input: ShortArray, frame: Int): List<FloatArray> {
        val inputs = ArrayList<FloatArray>()
        var offset = 0
        while (offset < input.size) {
            val end = minOf(offset + frame, input.size)
            window.append(input.copyOfRange(offset, end))
            offset = end
            while (window.stepReady) {
                window.advance()
                val size = if (inputs.isEmpty()) first else steady
                assertTrue(window.hasContext(size))
                FloatArray(size).also {
                    window.copyLastAsFloats(size, it)
                    inputs.add(it)
                }
            }
        }
        return inputs
    }

    @Test
    fun melInputIsTheLastFirstStepOrSteadySamplesOfTheInput() {
        val input = pcm(step * 12)
        val inputs = melInputsFor(OpenWakeWordAudioWindow(), input, frame = 512)

        assertEquals(12, inputs.size)
        for ((index, melInput) in inputs.withIndex()) {
            val consumed = (index + 1) * step
            val size = if (index == 0) first else steady
            assertEquals("size at step $index", size, melInput.size)
            assertArrayEquals(
                "mel input at step $index",
                floatsOf(input, consumed - size, consumed),
                melInput,
                0f,
            )
        }
    }

    @Test
    fun framingDoesNotChangeTheMelInputs() {
        val input = pcm(step * 9 + 100)
        val reference = melInputsFor(OpenWakeWordAudioWindow(), input, frame = 512)
        for (frame in intArrayOf(1, 97, 480, 1280, 3000)) {
            val inputs = melInputsFor(OpenWakeWordAudioWindow(), input, frame)
            assertEquals("steps with frame $frame", reference.size, inputs.size)
            for (index in reference.indices) {
                assertArrayEquals("step $index, frame $frame", reference[index], inputs[index], 0f)
            }
        }
    }

    @Test
    fun floatSamplesAreConvertedToPcm16LikeNativeSamples() {
        val shorts = pcm(step * 3)
        val fromFloats = OpenWakeWordAudioWindow().apply {
            append(FloatArray(shorts.size) { shorts[it].toFloat() / 32768f })
        }
        val fromShorts = OpenWakeWordAudioWindow().apply { append(shorts) }
        repeat(3) {
            fromFloats.advance()
            fromShorts.advance()
        }
        val expected = FloatArray(steady)
        val actual = FloatArray(steady)
        fromShorts.copyLastAsFloats(steady, expected)
        fromFloats.copyLastAsFloats(steady, actual)
        assertArrayEquals(expected, actual, 0f)
        assertArrayEquals(floatsOf(shorts, shorts.size - steady, shorts.size), actual, 0f)
    }

    @Test
    fun resetRestartsAtTheFirstStepWithoutOldAudio() {
        val window = OpenWakeWordAudioWindow()
        window.append(pcm(step * 4))
        repeat(4) { window.advance() }
        assertTrue(window.hasContext(steady))

        window.clear()
        assertFalse(window.stepReady)
        assertFalse(window.hasContext(first))

        val fresh = pcm(step * 2, offset = 50_000)
        window.append(fresh)
        window.advance()
        assertTrue(window.hasContext(first))
        assertFalse("only 1,280 samples exist after a reset", window.hasContext(steady))
        val melInput = FloatArray(first)
        window.copyLastAsFloats(first, melInput)
        assertArrayEquals(floatsOf(fresh, 0, first), melInput, 0f)

        window.advance()
        assertTrue(window.hasContext(steady))
        val second = FloatArray(steady)
        window.copyLastAsFloats(steady, second)
        assertArrayEquals(floatsOf(fresh, step * 2 - steady, step * 2), second, 0f)
    }

    @Test
    fun stepIsReadyOnlyWithAWholeStepPending() {
        val window = OpenWakeWordAudioWindow()
        window.append(pcm(step - 1))
        assertFalse(window.stepReady)
        window.append(pcm(1))
        assertTrue(window.stepReady)
        window.advance()
        assertFalse(window.stepReady)
    }

    @Test
    fun embeddingInputIsTheLastSeventySixMelRowsOldestFirst() {
        val rows = OpenWakeWordFrontendGeometry.EMBEDDING_MEL_ROWS
        val bins = OpenWakeWordFrontendGeometry.MEL_BINS
        val history = OpenWakeWordFeatureHistory(rows, bins, OpenWakeWordFrontendGeometry.MEL_SEED)
        fun row(index: Int) = FloatArray(bins) { index * 100f + it }
        val destination = FloatArray(rows * bins)

        // Before any push, the whole input is the seed.
        history.copyLast(rows, destination)
        assertArrayEquals(FloatArray(rows * bins) { 1f }, destination, 0f)

        val pushed = 5 + 8 * 20
        repeat(pushed) { history.push(row(it)) }
        history.copyLast(rows, destination)

        val expected = FloatArray(rows * bins)
        for (position in 0 until rows) row(pushed - rows + position).copyInto(expected, position * bins)
        assertArrayEquals(expected, destination, 0f)

        history.clear()
        history.copyLast(rows, destination)
        assertArrayEquals(FloatArray(rows * bins) { 1f }, destination, 0f)
    }

    @Test
    fun seededRowsPrecedeTheFirstPushedRowsUntilTheRingIsFull() {
        val rows = OpenWakeWordFrontendGeometry.EMBEDDING_MEL_ROWS
        val bins = OpenWakeWordFrontendGeometry.MEL_BINS
        val history = OpenWakeWordFeatureHistory(rows, bins, 1f)
        repeat(5) { history.push(FloatArray(bins) { 7f }) }
        val destination = FloatArray(rows * bins)
        history.copyLast(rows, destination)
        for (position in 0 until rows) {
            val expected = if (position < rows - 5) 1f else 7f
            assertEquals("row $position", expected, destination[position * bins], 0f)
        }
    }

    @Test
    fun tensorBuffersCarryInputAndOutputThroughDirectBuffers() {
        val buffers = OpenWakeWordTensorBuffers(inputElements = 6, outputElements = 3)
        val values = floatArrayOf(1.5f, -2f, 3f, 4.25f, -5f, 6f)
        buffers.load(values)

        assertTrue(buffers.input.isDirect && buffers.output.isDirect)
        assertEquals(ByteOrder.nativeOrder(), buffers.input.order())
        assertEquals(0, buffers.input.position())
        for (index in values.indices) assertEquals(values[index], buffers.input.getFloat(index * 4), 0f)

        val result = floatArrayOf(0.25f, 0.5f, 0.75f)
        for (index in result.indices) buffers.output.putFloat(index * 4, result[index])
        val read = FloatArray(3)
        buffers.readOutput(read)
        assertArrayEquals(result, read, 0f)

        // The same buffers serve the next call; load prepares the output for the interpreter again.
        buffers.load(FloatArray(6))
        assertEquals(0, buffers.output.position())
        assertEquals(0f, buffers.input.getFloat(0), 0f)
    }

    @Test
    fun originsSurviveManyTinyChunks() {
        val origins = OpenWakeWordWindowOriginBuffer()
        repeat(40) { origins.append(32, it * 2_000L) }
        // 40 chunks of 32 samples make exactly the first 1,280-sample window.
        assertEquals(OpenWakeWordWindowOrigin(0L, 39 * 2_000L + 2_000L), origins.takeWindow(1_280))
        origins.append(512, 100_000L)
        origins.append(768, 132_000L)
        assertEquals(OpenWakeWordWindowOrigin(100_000L, 132_000L + 48_000L), origins.takeWindow(1_280))
    }

    /**
     * The unit-test JVM has the HotSpot per-thread allocation counter; the Android compile
     * classpath has no `java.lang.management`, so it is reached by reflection.
     */
    private class AllocationCounter private constructor(
        private val bean: Any,
        private val bytes: java.lang.reflect.Method,
    ) {
        fun currentThreadBytes(): Long = bytes.invoke(bean, Thread.currentThread().id) as Long

        companion object {
            fun create(): AllocationCounter? = try {
                val factory = Class.forName("java.lang.management.ManagementFactory")
                val bean = factory.getMethod("getThreadMXBean").invoke(null)
                val type = Class.forName("com.sun.management.ThreadMXBean")
                if (!type.isInstance(bean)) null else {
                    val supported = type.getMethod("isThreadAllocatedMemorySupported").invoke(bean) as Boolean
                    if (!supported) null else {
                        type.getMethod("setThreadAllocatedMemoryEnabled", Boolean::class.javaPrimitiveType)
                            .invoke(bean, true)
                        AllocationCounter(bean, type.getMethod("getThreadAllocatedBytes", Long::class.javaPrimitiveType))
                    }
                }
            } catch (_: ReflectiveOperationException) {
                null
            }
        }
    }

    @Test
    fun steadyStateStepsAllocateNothingOnTheHeap() {
        val counter = AllocationCounter.create()
        assumeTrue("allocation counters unavailable on this JVM", counter != null)

        val window = OpenWakeWordAudioWindow()
        val origins = OpenWakeWordWindowOriginBuffer()
        val mels = OpenWakeWordFeatureHistory(76, 32, 1f)
        val embeddingInput = FloatArray(76 * 32)
        val melInput = FloatArray(steady)
        val row = FloatArray(32)
        val buffers = OpenWakeWordTensorBuffers(76 * 32, 96)
        val vector = FloatArray(96)
        val frame = pcm(512)
        var consumed = 0L
        var steps = 0

        fun oneFrame() {
            window.append(frame)
            origins.append(frame.size, consumed * 62L)
            consumed += frame.size
            while (window.stepReady) {
                origins.takeWindow(step) // returns the origin that belongs to the step's score record
                window.advance()
                window.copyLastAsFloats(if (steps == 0) first else steady, melInput)
                repeat(8) { mels.push(row) }
                mels.copyLast(76, embeddingInput)
                buffers.load(embeddingInput)
                buffers.readOutput(vector)
                steps++
            }
        }

        repeat(400) { oneFrame() } // warm up: sizes the pending buffer and the origin ring
        val stepsBefore = steps
        val before = counter!!.currentThreadBytes()
        repeat(1_000) { oneFrame() }
        val allocated = counter.currentThreadBytes() - before
        val measuredSteps = steps - stepsBefore

        // Only the OpenWakeWordWindowOrigin returned per step (it belongs to the score record) may
        // be allocated. The boxed history copied about 640 KB per step.
        val originObjectBytes = 32L
        val measurementSlackBytes = 1_024L // the reflective counter call allocates its arguments
        assertTrue(measuredSteps > 300)
        assertTrue(
            "allocated $allocated bytes over $measuredSteps steps",
            allocated <= measuredSteps * originObjectBytes + measurementSlackBytes,
        )
    }
}
