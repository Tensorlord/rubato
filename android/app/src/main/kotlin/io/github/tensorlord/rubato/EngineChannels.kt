package io.github.tensorlord.rubato

import android.content.Context
import io.flutter.plugin.common.BinaryMessenger

/**
 * The app's own platform channels on a Flutter engine. Both engine creation
 * paths call [register]: VoiceForegroundService.ensureFlutterEngine for an
 * engine the service creates, MainActivity.configureFlutterEngine on every
 * Activity attach (Flutter calls it for a cached engine too). A registrar
 * listed here answers on either engine; one called from a single path leaves
 * the other engine's Dart isolate without a handler.
 */
internal object EngineChannels {
    /**
     * Each registrar under the method channel it answers, in registration
     * order. Lambdas, not references: naming a registrar object would
     * initialise it, and some initialise Android state.
     */
    val registrars: Map<String, (BinaryMessenger, Context) -> Unit> = linkedMapOf(
        MediaSessionChannel.METHOD_CHANNEL_NAME to { m, c -> MediaSessionChannel.register(m, c) },
        VoiceServiceChannel.CHANNEL_NAME to { m, c -> VoiceServiceChannel.register(m, c) },
        VoiceFeedbackChannel.CHANNEL_NAME to { m, c -> VoiceFeedbackChannel.register(m, c) },
        QuickTalk.CHANNEL_NAME to { m, c -> QuickTalk.register(m, c) },
        OpenWakeWordChannel.CHANNEL_NAME to { m, c -> OpenWakeWordChannel.register(m, c) },
        AuthorizationCommitWitnessChannel.CHANNEL_NAME to { m, c -> AuthorizationCommitWitnessChannel.register(m, c) },
        SystemSpeechSessionChannel.CHANNEL_NAME to { m, c -> SystemSpeechSessionChannel.register(m, c) },
        CommandPcmChannel.CHANNEL_NAME to { m, c -> CommandPcmChannel.register(m, c) },
        DeviceIdentityChannel.CHANNEL_NAME to { m, c -> DeviceIdentityChannel.register(m, c) },
        SystemVolumeChannel.CHANNEL_NAME to { m, c -> SystemVolumeChannel.register(m, c) },
    )

    fun register(messenger: BinaryMessenger, context: Context) {
        registrars.values.forEach { register -> register(messenger, context) }
    }
}
