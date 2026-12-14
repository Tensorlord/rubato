package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceFeedbackCoordinatorTest {
    private class FakeSpeech : SpeechEngine {
        lateinit var callback: (Result<Unit>) -> Unit
        lateinit var readiness: (Result<Unit>) -> Unit
        var stopped = false
        var accepted = true
        var ready = true

        override fun whenReady(callback: (Result<Unit>) -> Unit) {
            if (ready) callback(Result.success(Unit)) else readiness = callback
        }

        override fun speak(
            text: String,
            utteranceId: String,
            callback: (Result<Unit>) -> Unit,
        ): Boolean {
            this.callback = callback
            return accepted
        }

        override fun stop() { stopped = true }
    }

    private class FakeFocus : SpeechAudioFocus {
        var acquired = 0
        var released = 0
        var grants = true
        val held: Boolean get() = acquired - released > 0

        override fun request(): Boolean {
            if (!grants) return false
            acquired++
            return true
        }

        override fun abandon() { released++ }
    }

    private class FakeCues : VoiceCuePlayer {
        var succeeds = false
        var throws = false
        override fun play(cue: VoiceCue): Boolean {
            if (throws) error("cue unavailable")
            return succeeds
        }
    }

    @Test
    fun `speech completion releases transient focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        var completed = false

        coordinator.speak("Hello") { completed = it.isSuccess }
        speech.callback(Result.success(Unit))

        assertTrue(completed)
        assertEquals(1, focus.acquired)
        assertEquals(1, focus.released)
    }

    @Test
    fun `audio focus is requested only after speech engine is ready`() {
        val speech = FakeSpeech().apply { ready = false }
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())

        coordinator.speak("Hello") { }
        assertEquals(0, focus.acquired)

        speech.readiness(Result.success(Unit))
        assertEquals(1, focus.acquired)
    }

    @Test
    fun `speech engine failure releases transient focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        var completed = false

        coordinator.speak("Hello") { completed = it.isFailure }
        speech.callback(Result.failure(IllegalStateException("engine failure")))

        assertTrue(completed)
        assertEquals(1, focus.released)
    }

    @Test
    fun `cancelling speech stops it and releases transient focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        var cancelled = false

        coordinator.speak("Hello") { cancelled = it.exceptionOrNull() is SpeechCancelledException }
        coordinator.cancel()
        speech.callback(Result.success(Unit))

        assertTrue(speech.stopped)
        assertTrue(cancelled)
        assertEquals(1, focus.released)
    }

    @Test
    fun `cue playback failure is returned as best effort status`() {
        val cues = FakeCues().apply { throws = true }
        val coordinator = VoiceFeedbackCoordinator(FakeSpeech(), FakeFocus(), cues)

        assertFalse(coordinator.play(VoiceCue.OUTCOME))
    }

    @Test
    fun `ducking is requested once and released when restored`() {
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(FakeSpeech(), focus, FakeCues())

        assertTrue(coordinator.duckPlayback())
        assertTrue(coordinator.duckPlayback())
        assertTrue(focus.held)
        coordinator.restorePlayback()
        coordinator.restorePlayback()

        assertEquals(1, focus.acquired)
        assertEquals(1, focus.released)
        assertFalse(focus.held)
    }

    @Test
    fun `restoring without ducking releases nothing`() {
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(FakeSpeech(), focus, FakeCues())

        coordinator.restorePlayback()

        assertEquals(0, focus.released)
    }

    @Test
    fun `refused focus reports false and holds nothing`() {
        val focus = FakeFocus().apply { grants = false }
        val coordinator = VoiceFeedbackCoordinator(FakeSpeech(), focus, FakeCues())

        assertFalse(coordinator.duckPlayback())
        coordinator.restorePlayback()

        assertFalse(focus.held)
        assertEquals(0, focus.released)
    }

    @Test
    fun `a spoken question and its answer capture keep one uninterrupted focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())

        coordinator.duckPlayback()
        coordinator.speak("Which album?") { }
        speech.callback(Result.success(Unit))

        // The question is over and the answer is being captured.
        assertTrue(focus.held)
        assertEquals(1, focus.acquired)
        assertEquals(0, focus.released)

        coordinator.restorePlayback()

        assertFalse(focus.held)
        assertEquals(1, focus.released)
    }

    @Test
    fun `speech started while ducking does not request focus again`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        coordinator.duckPlayback()

        coordinator.speak("Which album?") { }

        assertEquals(1, focus.acquired)
    }

    @Test
    fun `Stop during a question releases the focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        var cancelled = false
        coordinator.duckPlayback()
        coordinator.speak("Which album?") { cancelled = it.exceptionOrNull() is SpeechCancelledException }

        // What the run retirement does: cancel the speech, end the ducking.
        coordinator.cancel()
        coordinator.restorePlayback()

        assertTrue(cancelled)
        assertFalse(focus.held)
        assertEquals(1, focus.acquired)
        assertEquals(1, focus.released)
    }

    @Test
    fun `cancelling speech keeps the ducking of the capture that follows`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        coordinator.duckPlayback()
        coordinator.speak("Which album?") { }

        coordinator.cancel()

        assertTrue(focus.held)
        coordinator.restorePlayback()
        assertFalse(focus.held)
    }

    @Test
    fun `speech failure while ducking does not release the capture focus`() {
        val speech = FakeSpeech()
        val focus = FakeFocus()
        val coordinator = VoiceFeedbackCoordinator(speech, focus, FakeCues())
        coordinator.duckPlayback()
        coordinator.speak("Hello") { }

        speech.callback(Result.failure(IllegalStateException("engine failure")))

        assertTrue(focus.held)
        coordinator.restorePlayback()
        assertFalse(focus.held)
    }

    @Test
    fun `cues never take focus`() {
        val focus = FakeFocus()
        val cues = FakeCues().apply { succeeds = true }
        val coordinator = VoiceFeedbackCoordinator(FakeSpeech(), focus, cues)

        assertTrue(coordinator.play(VoiceCue.CAPTURE_READY))
        assertTrue(coordinator.play(VoiceCue.OUTCOME))

        assertEquals(0, focus.acquired)
    }
}
