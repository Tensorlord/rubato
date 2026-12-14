package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * VoiceForegroundService.ensureFlutterEngine and MainActivity.configureFlutterEngine
 * both register through [EngineChannels], so its registrars are the channels the
 * Dart isolate of either engine can call.
 * A host test cannot create the engine: FlutterEngine loads the native library and
 * most registrars call Android APIs when they register.
 */
class EngineChannelsTest {
    @Test
    fun anEngineTheServiceCreatesAnswersEveryMethodChannelTheDartSideCalls() {
        // The method channels lib/ opens, except rubato/spotify_launch,
        // which MainActivity binds to each Activity.
        val dartMethodChannels = setOf(
            "rubato/authorization_commit_witness",
            "rubato/command_pcm",
            "rubato/device_identity",
            "rubato/media_session/status",
            "rubato/openwakeword",
            "rubato/quick_talk",
            "rubato/system_speech",
            "rubato/system_volume",
            "rubato/voice_feedback",
            "rubato/voice_service",
        )

        assertEquals(dartMethodChannels, EngineChannels.registrars.keys)
    }
}
