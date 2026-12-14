package io.github.tensorlord.rubato

import android.content.Context
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel

/**
 * Bridge between the track-change sources and Dart.
 *
 * Event channel `rubato/media_session/events` — one wire, a `type`
 * discriminator:
 *  - `metadataChanged` / `playbackStateChanged`: {title, artist, durationMs,
 *    positionMs, state}
 *  - `sessionGone`: {}
 *  - `pushStatus`: {accessGranted, tokenObserved}
 *
 * Method channel `rubato/media_session/status`:
 *  - `notificationAccessGranted` -> Boolean (startup gate / grant screen)
 *
 * Registered through [EngineChannels] on both engine creation paths (the
 * voice foreground service and the Activity).
 */
object MediaSessionChannel {
    const val EVENT_CHANNEL_NAME = "rubato/media_session/events"
    const val METHOD_CHANNEL_NAME = "rubato/media_session/status"
    const val METHOD_NOTIFICATION_ACCESS_GRANTED = "notificationAccessGranted"

    private var sink: EventChannel.EventSink? = null

    // configureFlutterEngine runs once per FlutterEngine; an activity
    // recreation not covered by configChanges gets a fresh engine whose
    // messenger differs, so key registration on the messenger identity
    // instead of a boolean flag.
    private var registeredMessenger: BinaryMessenger? = null

    fun register(messenger: BinaryMessenger, context: Context) {
        if (registeredMessenger === messenger) return
        registeredMessenger = messenger
        // Channels created for a previous engine were bound to a dead
        // messenger; drop any sink captured there — the fresh Dart side
        // re-subscribes through onListen.
        sink = null

        EventChannel(messenger, EVENT_CHANNEL_NAME).setStreamHandler(
            object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    sink = events
                    SpotifyMediaSessionListener.emitCurrentSnapshot()
                    reportPushStatus(
                        accessGranted = NotificationAccess.isGranted(context),
                        tokenObserved = SpotifyMediaSessionListener.isAttached(),
                    )
                }

                override fun onCancel(arguments: Any?) {
                    sink = null
                }
            },
        )

        MethodChannel(messenger, METHOD_CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                METHOD_NOTIFICATION_ACCESS_GRANTED ->
                    result.success(NotificationAccess.isGranted(context))
                else -> result.notImplemented()
            }
        }
    }

    fun emit(event: Map<String, Any?>) {
        sink?.success(event)
    }

    fun reportPushStatus(accessGranted: Boolean, tokenObserved: Boolean) {
        emit(
            mapOf(
                "type" to "pushStatus",
                "accessGranted" to accessGranted,
                "tokenObserved" to tokenObserved,
            ),
        )
    }
}
