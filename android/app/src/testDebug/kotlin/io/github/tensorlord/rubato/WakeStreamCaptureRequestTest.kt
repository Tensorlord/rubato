package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class WakeStreamCaptureRequestTest {
    @Test
    fun aValidRequestAsksForItsSecondsOfSamples() {
        val request = WakeStreamCaptureRequest.parse("""{"seconds": 10}""")

        assertEquals(10, request.seconds)
        assertEquals(160_000, request.samples)
    }

    @Test
    fun theLargestAllowedRequestIsAccepted() {
        val request = WakeStreamCaptureRequest.parse(
            """{"seconds": ${WakeStreamCaptureRequest.MAX_SECONDS}}""",
        )

        assertEquals(WakeStreamCaptureRequest.MAX_SECONDS, request.seconds)
    }

    @Test
    fun anInvalidRequestIsRefusedByName() {
        val refused = mapOf(
            "zero seconds" to """{"seconds": 0}""",
            "negative seconds" to """{"seconds": -3}""",
            "above the maximum" to """{"seconds": ${WakeStreamCaptureRequest.MAX_SECONDS + 1}}""",
            "fractional seconds" to """{"seconds": 2.5}""",
            "text seconds" to """{"seconds": "10"}""",
            "missing seconds" to """{}""",
            "not JSON" to "ten",
        )
        refused.forEach { (name, text) ->
            assertThrows(name, IllegalArgumentException::class.java) {
                WakeStreamCaptureRequest.parse(text)
            }
        }
    }
}
