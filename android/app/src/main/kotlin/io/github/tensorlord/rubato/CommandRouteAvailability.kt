package io.github.tensorlord.rubato

/** Why headset command capture is off; the ordinary built-in path stays in use. */
internal enum class CommandRouteUnavailability {
    /** API 24 to 30: no communication-device API; the built-in path is the explicit limit. */
    API_LEVEL,
    /** The manifest is absent, invalid or still carries an unknown input. */
    MANIFEST_REJECTED,
    /** Valid manifest with production rollout off. */
    ROLLOUT_DISABLED,
}

internal sealed class CommandRouteAvailability {
    data class Available(val configuration: VoiceAudioRoutingConfiguration) : CommandRouteAvailability()
    data class Unavailable(val reason: CommandRouteUnavailability) : CommandRouteAvailability()

    companion object {
        /** `AudioManager.setCommunicationDevice` and its listener exist from API 31. */
        const val MIN_COMMUNICATION_DEVICE_API = 31

        fun evaluate(sdkInt: Int, loadConfiguration: () -> VoiceAudioRoutingConfiguration): CommandRouteAvailability {
            if (sdkInt < MIN_COMMUNICATION_DEVICE_API) return Unavailable(CommandRouteUnavailability.API_LEVEL)
            val configuration = try {
                loadConfiguration()
            } catch (_: Exception) {
                return Unavailable(CommandRouteUnavailability.MANIFEST_REJECTED)
            }
            if (!configuration.headsetCommandCaptureEnabled) {
                return Unavailable(CommandRouteUnavailability.ROLLOUT_DISABLED)
            }
            return Available(configuration)
        }
    }
}

/** Which engine registered the native channel. */
internal enum class CaptureChannelCaller { PRODUCTION_SERVICE, ACTIVITY }

/** What a route-holding or route-selecting request is for. */
internal enum class CaptureRoutePurpose { COMMAND, EVALUATION }

/**
 * Evaluation fence: the production service can never reach the
 * evaluation route (strict SCO evaluator, route probe). The evaluation path
 * holds a route only for its own run and clears it in that run's cleanup.
 */
internal object CaptureRouteFence {
    fun admits(caller: CaptureChannelCaller, purpose: CaptureRoutePurpose): Boolean =
        !(caller == CaptureChannelCaller.PRODUCTION_SERVICE && purpose == CaptureRoutePurpose.EVALUATION)
}
