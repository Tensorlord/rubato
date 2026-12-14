package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SystemMusicVolumeTest {
    /** A stream with indexes 0..[maxIndex]; [fixed] ignores writes like a fixed-volume output. */
    private class FakeStream(
        override val maxIndex: Int,
        start: Int,
        private val fixed: Boolean = false,
    ) : MusicStream {
        private var level = start
        override var index: Int
            get() = level
            set(value) {
                if (!fixed) level = value
            }
    }

    @Test
    fun aStepMovesByTheRequestedPercentOfTheRange() {
        // 50 of 100 is 50%; plus 10% is index 60.
        val stream = FakeStream(maxIndex = 100, start = 50)

        assertEquals(60, SystemMusicVolume.step(stream, 10))
        assertEquals(60, stream.index)
        assertEquals(50, SystemMusicVolume.step(stream, -10))
    }

    @Test
    fun theResultIsTheLevelReadBackAsAPercent() {
        // 15 steps: 5 of 15 is 33%; plus 10% is 43%, which is index 6 (round(6.45)) = 40%.
        val stream = FakeStream(maxIndex = 15, start = 5)

        assertEquals(40, SystemMusicVolume.step(stream, 10))
        assertEquals(6, stream.index)
    }

    @Test
    fun aStepOnACoarseRangeStillMovesOneIndex() {
        // 5 steps: 10% is half an index. 2 of 5 is 40%; minus 10% rounds back to 2, so move to 1.
        val down = FakeStream(maxIndex = 5, start = 2)
        assertEquals(20, SystemMusicVolume.step(down, -10))
        assertEquals(1, down.index)

        // 4 steps: 1 of 4 is 25%; plus 10% is 35%, 1.4 rounds back to 1, so move to 2.
        val up = FakeStream(maxIndex = 4, start = 1)
        assertEquals(50, SystemMusicVolume.step(up, 10))
        assertEquals(2, up.index)
    }

    @Test
    fun theLevelStaysWithinTheRange() {
        assertEquals(100, SystemMusicVolume.step(FakeStream(maxIndex = 15, start = 15), 10))
        assertEquals(0, SystemMusicVolume.step(FakeStream(maxIndex = 15, start = 0), -10))
    }

    @Test
    fun anOutputThatKeepsItsLevelIsNotReportedAsChanged() {
        assertNull(SystemMusicVolume.step(FakeStream(maxIndex = 15, start = 5, fixed = true), 10))
    }

    @Test
    fun aStreamWithoutARangeCannotBeStepped() {
        assertNull(SystemMusicVolume.step(FakeStream(maxIndex = 0, start = 0), 10))
    }
}
