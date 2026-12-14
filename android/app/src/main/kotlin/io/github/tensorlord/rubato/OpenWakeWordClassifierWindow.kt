package io.github.tensorlord.rubato

/**
 * Classifier input geometry `[1, windowCount, featureSize]`, read from the
 * loaded classifier's input tensor. The feature size is pinned by the embedding
 * model; the window count is whatever the trained head declares.
 */
internal data class OpenWakeWordClassifierGeometry(
    val windowCount: Int,
    val featureSize: Int,
) {
    val inputElements: Int get() = windowCount * featureSize

    fun acceptsInputShape(shape: IntArray): Boolean =
        shape.contentEquals(intArrayOf(1, windowCount, featureSize))

    companion object {
        /** Bounded feature history; a classifier cannot ask for more windows than this. */
        const val FEATURE_HISTORY_CAPACITY = 120

        /** Geometry for a `[1, N, 96]` input with `1 <= N <= history capacity`, otherwise null. */
        fun fromInputShape(shape: IntArray): OpenWakeWordClassifierGeometry? {
            if (shape.size != 3 || shape[0] != 1) return null
            if (shape[1] !in 1..FEATURE_HISTORY_CAPACITY) return null
            if (shape[2] != OpenWakeWordEmbeddingContract.OUTPUT_ELEMENTS) return null
            return OpenWakeWordClassifierGeometry(shape[1], shape[2])
        }
    }
}

/**
 * Earliest detector step at which a classifier of a given window count sees
 * only features computed over real audio.
 *
 * The mel history is seeded with 76 rows of ones; the first step appends 5 real
 * rows and every later step 8. The embedding input is the last 76 rows, so the
 * first embedding over real rows only is produced at step
 * `ceil((76 - 5) / 8) = 9`. A window of N features then has no seed content
 * once `step - (N - 1) >= 9`, that is from step `N + 8`.
 */
internal object OpenWakeWordWarmupPolicy {
    private const val EMBEDDING_MEL_ROWS = 76
    private const val FIRST_STEP_MEL_ROWS = 5
    private const val STEADY_STEP_MEL_ROWS = 8

    /** First step whose embedding input contains no seeded mel rows. */
    val firstRealEmbeddingStep: Long =
        ((EMBEDDING_MEL_ROWS - FIRST_STEP_MEL_ROWS + STEADY_STEP_MEL_ROWS - 1) / STEADY_STEP_MEL_ROWS).toLong()

    fun minimumWarmupSteps(windowCount: Int): Long {
        require(windowCount >= 1) { "window count must be positive" }
        return firstRealEmbeddingStep + windowCount - 1L
    }
}

/**
 * Bounded ring of fixed-size float rows seeded with [seed], oldest first. The
 * classifier keeps embedding vectors in one (seed 0), the embedding input keeps
 * mel rows in another (seed 1). Pushing is allocation free; the last N rows are
 * copied oldest to newest.
 */
internal class OpenWakeWordFeatureHistory(
    private val capacity: Int = OpenWakeWordClassifierGeometry.FEATURE_HISTORY_CAPACITY,
    private val featureSize: Int = OpenWakeWordEmbeddingContract.OUTPUT_ELEMENTS,
    private val seed: Float = 0f,
) {
    private val ring = Array(capacity) { FloatArray(featureSize) }
    private var next = 0

    init {
        require(capacity > 0 && featureSize > 0) { "history dimensions must be positive" }
        clear()
    }

    fun clear() {
        ring.forEach { it.fill(seed) }
        next = 0
    }

    fun push(vector: FloatArray) {
        require(vector.size == featureSize) { "feature vector must contain $featureSize values" }
        vector.copyInto(ring[next])
        next = (next + 1) % capacity
    }

    /** Copies the newest [count] vectors into [destination], oldest first. */
    fun copyLast(count: Int, destination: FloatArray) {
        require(count in 1..capacity) { "window count must be within the history capacity" }
        require(destination.size == count * featureSize) { "destination must hold count * featureSize values" }
        for (index in 0 until count) {
            val source = ring[(next - count + index + capacity) % capacity]
            source.copyInto(destination, index * featureSize)
        }
    }
}
