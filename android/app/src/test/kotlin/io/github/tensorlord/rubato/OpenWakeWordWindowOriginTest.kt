package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class OpenWakeWordWindowOriginTest {
    @Test
    fun fullAdmissionReportsDepthAndOldestTimestamp() {
        val admissions = OpenWakeWordAdmissionLedger(8)
        repeat(8) { index -> assertEquals(1, admissions.reserve((index + 1) * 1_000L).queueDepth - index) }

        val rejected = admissions.reserve(99_000L)
        assertNull(rejected.admission)
        assertEquals(8, rejected.queueDepth)
        assertEquals(1_000L, rejected.oldestTimestampUs)
    }

    @Test
    fun overlappingWindowsKeepTheRemainderOrigin() {
        val origins = OpenWakeWordWindowOriginBuffer()
        origins.append(512, 0L)
        origins.append(512, 32_000L)
        origins.append(512, 64_000L)

        assertEquals(OpenWakeWordWindowOrigin(0L, 80_000L), origins.takeWindow(1_280))
        // The second window starts at sample 256 of frame 3 (80 ms), not at
        // the previous start plus a theoretical 80 ms.
        origins.append(512, 96_000L)
        origins.append(512, 128_000L)
        origins.append(512, 160_000L)
        assertEquals(OpenWakeWordWindowOrigin(80_000L, 160_000L), origins.takeWindow(1_280))
    }

    @Test
    fun gapsRemainVisibleInTheWindowCaptureEnd() {
        val origins = OpenWakeWordWindowOriginBuffer()
        origins.append(512, 0L)
        origins.append(512, 32_000L)
        origins.append(512, 100_000L)
        assertEquals(OpenWakeWordWindowOrigin(0L, 116_000L), origins.takeWindow(1_280))

        // A pause before frame 3 is represented by its source origin; the
        // next window starts at sample 256 of frame 3 (116 ms), not at the
        // previous start plus a theoretical 80 ms.
        origins.append(512, 132_000L)
        origins.append(512, 164_000L)
        origins.append(512, 196_000L)
        assertEquals(OpenWakeWordWindowOrigin(116_000L, 196_000L), origins.takeWindow(1_280))
    }
}
