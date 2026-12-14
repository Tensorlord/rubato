package io.github.tensorlord.rubato

/**
 * The only states the foreground notification may show: no transcript, reply
 * or Spotify metadata. [wireName] is the Dart
 * `VoiceListeningPhase` enum name.
 */
enum class VoiceServiceNotificationState(
    val wireName: String,
    val contentText: String,
) {
    ARMED("armed", "Listening for the wake word"),
    PROCESSING("processing", "Working on a command"),
    STOPPED("stopped", "Not listening");

    companion object {
        /** Unknown or missing names fail closed to [STOPPED]. */
        fun fromWire(name: String?): VoiceServiceNotificationState =
            values().firstOrNull { it.wireName == name } ?: STOPPED
    }
}
