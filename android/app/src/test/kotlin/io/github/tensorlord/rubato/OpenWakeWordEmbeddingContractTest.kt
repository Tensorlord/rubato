package io.github.tensorlord.rubato

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OpenWakeWordEmbeddingContractTest {
    @Test
    fun acceptsPinnedFourDimensionalOutputOnly() {
        assertTrue(OpenWakeWordEmbeddingContract.acceptsOutputShape(intArrayOf(1, 1, 1, 96)))
        assertFalse(OpenWakeWordEmbeddingContract.acceptsOutputShape(intArrayOf(1, 1, 96)))
        assertFalse(OpenWakeWordEmbeddingContract.acceptsOutputShape(intArrayOf(1, 1, 2, 48)))
    }

    @Test
    fun flattensAFiniteNinetySixElementVector() {
        val values = FloatArray(96) { it.toFloat() }

        assertArrayEquals(values, OpenWakeWordEmbeddingContract.flattenFinite(values), 0f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteEmbeddingValues() {
        val values = FloatArray(96)
        values[95] = Float.NaN

        OpenWakeWordEmbeddingContract.flattenFinite(values)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsWrongElementCount() {
        OpenWakeWordEmbeddingContract.flattenFinite(FloatArray(95))
    }

    @Test
    fun melBuffersAreReusedForEachStableShape() {
        val cache = OpenWakeWordMelBufferCache()

        val first1280 = cache.forShape(1_280, 5)
        assertSame(first1280, cache.forShape(1_280, 5))
        assertSame(first1280.input, cache.forShape(1_280, 5).input)

        val first1760 = cache.forShape(1_760, 8)
        assertSame(first1760, cache.forShape(1_760, 8))
        assertFalse(first1280 === first1760)
    }

    @Test
    fun melInterpreterResizesOnlyWhenInputShapeChanges() {
        val shapes = OpenWakeWordMelInputShapeCache()

        assertTrue(shapes.needsResize(1_280))
        shapes.markResized(1_280)
        assertFalse(shapes.needsResize(1_280))
        assertTrue(shapes.needsResize(1_760))
        shapes.markResized(1_760)
        assertFalse(shapes.needsResize(1_760))
    }
}
