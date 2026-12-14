package io.github.tensorlord.rubato

import android.app.Notification
import android.media.MediaMetadata
import android.media.session.MediaController
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log

/**
 * Track-change push source.
 *
 * A NotificationListenerService that watches Spotify's playback notification,
 * reads its EXTRA_MEDIA_SESSION token, and attaches a [MediaController] whose
 * callbacks are forwarded to Dart via [MediaSessionChannel].
 *
 * Defensive contract:
 * - The token is optional in the wild (OEMs may strip extras). When a
 *   Spotify notification is observed WITHOUT a token and no controller is
 *   attached, the listener reports `pushStatus(tokenObserved=false)` so Dart
 *   falls back to polling. A later notification WITH a token re-enables push.
 * - `sessionGone` is emitted on onSessionDestroyed and on playback-notification
 *   removal, never on pause (Spotify keeps the session while paused).
 */
class SpotifyMediaSessionListener : NotificationListenerService() {

    companion object {
        private const val TAG = "SpotifyMediaSession"
        const val SPOTIFY_PACKAGE = "com.spotify.music"

        @Volatile
        private var activeInstance: SpotifyMediaSessionListener? = null

        /** True while the system-bound listener holds a live controller for Spotify's session. */
        fun isAttached(): Boolean = activeInstance?.controller != null

        /** Re-emits the current metadata/state snapshot (used when Dart subscribes). */
        fun emitCurrentSnapshot() {
            activeInstance?.emitCurrentSnapshotInternal()
        }
    }

    private var controller: MediaController? = null

    private val callback = object : MediaController.Callback() {
        override fun onMetadataChanged(metadata: MediaMetadata?) {
            val m = metadata ?: return
            MediaSessionChannel.emit(
                mapOf(
                    "type" to "metadataChanged",
                    "title" to (m.getString(MediaMetadata.METADATA_KEY_TITLE)
                        ?: m.getString(MediaMetadata.METADATA_KEY_DISPLAY_TITLE)),
                    "artist" to (m.getString(MediaMetadata.METADATA_KEY_ARTIST)
                        ?: m.getString(MediaMetadata.METADATA_KEY_ALBUM_ARTIST)),
                    "durationMs" to m.getLong(MediaMetadata.METADATA_KEY_DURATION)
                        .takeIf { it > 0 },
                    "positionMs" to controller?.playbackState?.position,
                    "state" to playbackStateName(controller?.playbackState),
                )
            )
        }

        override fun onPlaybackStateChanged(state: PlaybackState?) {
            val s = state ?: return
            val metadata = controller?.metadata
            MediaSessionChannel.emit(
                mapOf(
                    "type" to "playbackStateChanged",
                    "title" to metadata?.getString(MediaMetadata.METADATA_KEY_TITLE),
                    "artist" to metadata?.getString(MediaMetadata.METADATA_KEY_ARTIST),
                    "durationMs" to metadata?.getLong(MediaMetadata.METADATA_KEY_DURATION)
                        ?.takeIf { it > 0 },
                    "positionMs" to s.position,
                    "state" to playbackStateName(s),
                )
            )
        }

        override fun onSessionDestroyed() {
            detachController()
            MediaSessionChannel.emit(mapOf("type" to "sessionGone"))
            MediaSessionChannel.reportPushStatus(
                accessGranted = NotificationAccess.isGranted(this@SpotifyMediaSessionListener),
                tokenObserved = false,
            )
        }
    }

    override fun onListenerConnected() {
        super.onListenerConnected()
        activeInstance = this
        // Push the granted state to Dart and attach to an already-existing
        // Spotify notification (app opened while Spotify is playing).
        MediaSessionChannel.reportPushStatus(accessGranted = true, tokenObserved = false)
        attachToSpotifyNotification()
    }

    override fun onListenerDisconnected() {
        super.onListenerDisconnected()
        if (activeInstance === this) activeInstance = null
        detachController()
        MediaSessionChannel.reportPushStatus(accessGranted = false, tokenObserved = false)
    }

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        if (sbn.packageName != SPOTIFY_PACKAGE) return
        val token = mediaSessionToken(sbn.notification)
        if (token == null) {
            // Defensive: Spotify notification without EXTRA_MEDIA_SESSION.
            // Keep any live controller; only downgrade when nothing is attached.
            if (controller == null) {
                MediaSessionChannel.reportPushStatus(
                    accessGranted = NotificationAccess.isGranted(this),
                    tokenObserved = false,
                )
            }
            return
        }
        attach(token)
    }

    override fun onNotificationRemoved(sbn: StatusBarNotification) {
        if (sbn.packageName != SPOTIFY_PACKAGE) return
        // Playback notification dismissed: assume the session context is gone
        // (the Dart poller confirms). Spotify re-posts the notification on the
        // next state change, which re-attaches push.
        if (controller != null) {
            detachController()
            MediaSessionChannel.emit(mapOf("type" to "sessionGone"))
            MediaSessionChannel.reportPushStatus(
                accessGranted = NotificationAccess.isGranted(this),
                tokenObserved = false,
            )
        }
    }

    private fun emitCurrentSnapshotInternal() {
        val c = controller ?: return
        c.metadata?.let { callback.onMetadataChanged(it) }
        c.playbackState?.let { callback.onPlaybackStateChanged(it) }
    }

    private fun attach(token: MediaSession.Token) {
        if (controller?.sessionToken == token) return
        detachController()
        val c = MediaController(this, token)
        c.registerCallback(callback)
        controller = c
        MediaSessionChannel.reportPushStatus(accessGranted = true, tokenObserved = true)
        // Emit a snapshot immediately so Dart has the current track without
        // waiting for the next callback.
        emitCurrentSnapshotInternal()
    }

    private fun detachController() {
        controller?.unregisterCallback(callback)
        controller = null
    }

    private fun attachToSpotifyNotification() {
        val sbn = activeNotifications.firstOrNull { it.packageName == SPOTIFY_PACKAGE }
            ?: return
        onNotificationPosted(sbn)
    }

    @Suppress("DEPRECATION")
    private fun mediaSessionToken(notification: Notification): MediaSession.Token? {
        val extras = notification.extras
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            extras.getParcelable(Notification.EXTRA_MEDIA_SESSION, MediaSession.Token::class.java)
        } else {
            extras.getParcelable(Notification.EXTRA_MEDIA_SESSION)
        }
    }

    private fun playbackStateName(state: PlaybackState?): String? = when (state?.state) {
        PlaybackState.STATE_PLAYING -> "playing"
        PlaybackState.STATE_PAUSED -> "paused"
        PlaybackState.STATE_STOPPED -> "stopped"
        PlaybackState.STATE_BUFFERING, PlaybackState.STATE_CONNECTING -> "buffering"
        PlaybackState.STATE_NONE -> "none"
        null -> null
        else -> {
            Log.w(TAG, "unmapped playback state ${state.state}")
            "unknown"
        }
    }
}
