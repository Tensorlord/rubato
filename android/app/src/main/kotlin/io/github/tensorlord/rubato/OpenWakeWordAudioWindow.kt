package io.github.tensorlord.rubato

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Frontend geometry fixed by the pinned openWakeWord mel and embedding models. */
internal object OpenWakeWordFrontendGeometry {
    /** Samples consumed per detector step (80 ms at 16 kHz). */
    const val STEP_SAMPLES = 1280

    /** Mel input of the first step after a reset: only the first step's samples. */
    const val FIRST_INPUT_SAMPLES = 1280

    /** Mel input of every later step: the step's samples plus 480 of context. */
    const val STEADY_INPUT_SAMPLES = 1760

    const val MEL_BINS = 32

    /** Mel rows the embedding model reads, oldest first. */
    const val EMBEDDING_MEL_ROWS = 76

    /** The history is seeded with ones so the first embeddings see a defined input. */
    const val MEL_SEED = 1f
}

/**
 * Primitive staging of PCM16 for the wake loop. Samples wait in [append]'s pending
 * buffer until a whole step is available; [advance] moves one step into a fixed
 * window of the last [OpenWakeWordFrontendGeometry.STEADY_INPUT_SAMPLES] samples,
 * which is the largest mel input. Nothing here allocates once the pending buffer
 * has reached the size of the largest frame seen.
 */
internal class OpenWakeWordAudioWindow {
    private var pending = ShortArray(OpenWakeWordFrontendGeometry.STEP_SAMPLES + FIRST_FRAME_SAMPLES)
    private var pendingCount = 0
    private val window = ShortArray(OpenWakeWordFrontendGeometry.STEADY_INPUT_SAMPLES)
    private var filled = 0

    val stepReady: Boolean get() = pendingCount >= OpenWakeWordFrontendGeometry.STEP_SAMPLES

    /** Samples appended but not yet moved into the window by [advance]. */
    val pendingSamples: Int get() = pendingCount

    fun append(samples: ShortArray) {
        ensurePending(samples.size)
        samples.copyInto(pending, pendingCount)
        pendingCount += samples.size
    }

    /** Appends float samples converted with [OpenWakeWordPcm16.convert]. */
    fun append(samples: FloatArray) {
        ensurePending(samples.size)
        for (index in samples.indices) {
            pending[pendingCount + index] = OpenWakeWordPcm16.convert(samples[index])
        }
        pendingCount += samples.size
    }

    /** Moves the oldest step of pending samples into the window. */
    fun advance() {
        check(stepReady) { "fewer than one step of samples is pending" }
        val step = OpenWakeWordFrontendGeometry.STEP_SAMPLES
        val size = window.size
        window.copyInto(window, 0, step, size)
        pending.copyInto(window, size - step, 0, step)
        pending.copyInto(pending, 0, step, pendingCount)
        pendingCount -= step
        filled = minOf(filled + step, size)
    }

    /** True once at least [count] consumed samples are in the window. */
    fun hasContext(count: Int): Boolean = count in 1..window.size && filled >= count

    /** Copies the newest [count] consumed samples, oldest first, as floats of their PCM16 value. */
    fun copyLastAsFloats(count: Int, destination: FloatArray) {
        require(hasContext(count)) { "not enough consumed samples for $count" }
        require(destination.size >= count) { "destination is smaller than $count" }
        val from = window.size - count
        for (index in 0 until count) destination[index] = window[from + index].toFloat()
    }

    fun clear() {
        pendingCount = 0
        filled = 0
        window.fill(0)
    }

    private fun ensurePending(extra: Int) {
        val needed = pendingCount + extra
        if (needed > pending.size) pending = pending.copyOf(needed)
    }

    private companion object {
        /** Typical native frame; sizes the pending buffer once so steady state never grows it. */
        const val FIRST_FRAME_SAMPLES = 512
    }
}

/**
 * Direct input and output buffers of one interpreter shape, allocated once and
 * reused for every inference. Float views avoid per-call element loops and
 * allocations.
 */
internal class OpenWakeWordTensorBuffers(val inputElements: Int, val outputElements: Int) {
    val input: ByteBuffer = ByteBuffer.allocateDirect(inputElements * 4).order(ByteOrder.nativeOrder())
    val output: ByteBuffer = ByteBuffer.allocateDirect(outputElements * 4).order(ByteOrder.nativeOrder())
    private val inputFloats: FloatBuffer = input.asFloatBuffer()
    private val outputFloats: FloatBuffer = output.asFloatBuffer()

    /** Fills the input from [values] and leaves both buffers ready for `Interpreter.run`. */
    fun load(values: FloatArray) {
        require(values.size == inputElements) { "input must contain $inputElements values" }
        inputFloats.clear()
        inputFloats.put(values)
        input.rewind()
        output.clear()
    }

    /** Copies the output written by `Interpreter.run` into [destination]. */
    fun readOutput(destination: FloatArray) {
        require(destination.size == outputElements) { "destination must hold $outputElements values" }
        outputFloats.clear()
        outputFloats.get(destination)
    }
}
