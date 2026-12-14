package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

/**
 * The foreground notification shows privacy-safe state only: armed,
 * processing or stopped. The wire names are the Dart
 * `VoiceListeningPhase` enum names.
 */
class VoiceServiceNotificationStateTest {

    @Test
    fun wireNamesMatchTheDartPhases() {
        assertEquals(
            listOf("armed", "processing", "stopped"),
            VoiceServiceNotificationState.values().map { it.wireName },
        )
    }

    @Test
    fun eachWireNameSelectsItsState() {
        assertEquals(
            VoiceServiceNotificationState.ARMED,
            VoiceServiceNotificationState.fromWire("armed"),
        )
        assertEquals(
            VoiceServiceNotificationState.PROCESSING,
            VoiceServiceNotificationState.fromWire("processing"),
        )
        assertEquals(
            VoiceServiceNotificationState.STOPPED,
            VoiceServiceNotificationState.fromWire("stopped"),
        )
    }

    @Test
    fun anUnknownOrMissingStateFailsClosedToStopped() {
        assertEquals(
            VoiceServiceNotificationState.STOPPED,
            VoiceServiceNotificationState.fromWire("Now playing: some song"),
        )
        assertEquals(
            VoiceServiceNotificationState.STOPPED,
            VoiceServiceNotificationState.fromWire(null),
        )
    }

    @Test
    fun theStatesReadDifferentlyToTheUser() {
        val texts = VoiceServiceNotificationState.values().map { it.contentText }
        assertEquals(texts.size, texts.toSet().size)
        assertNotEquals("", texts.first())
    }

    @Test
    fun theChannelPayloadCarriesOnlyThePhaseName() {
        assertEquals(
            VoiceServiceNotificationState.PROCESSING,
            VoiceServiceChannel.notificationStateFrom(mapOf("phase" to "processing")),
        )
        // Extra members (a transcript, say) are never read.
        assertEquals(
            VoiceServiceNotificationState.STOPPED,
            VoiceServiceChannel.notificationStateFrom(
                mapOf("transcript" to "play something", "phase" to 7),
            ),
        )
        assertEquals(
            VoiceServiceNotificationState.STOPPED,
            VoiceServiceChannel.notificationStateFrom("armed"),
        )
    }
}
