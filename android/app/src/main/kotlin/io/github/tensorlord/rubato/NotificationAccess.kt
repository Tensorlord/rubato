package io.github.tensorlord.rubato

import android.content.Context
import android.provider.Settings

/**
 * Notification-access state for [SpotifyMediaSessionListener], read from
 * Settings.Secure.ENABLED_NOTIFICATION_LISTENERS (no androidx dependency).
 */
object NotificationAccess {
    // Settings.Secure.ENABLED_NOTIFICATION_LISTENERS is @hide (not in the
    // public SDK android.jar), so the setting name is used as a literal —
    // the standard pattern for reading notification-listener access.
    private const val ENABLED_NOTIFICATION_LISTENERS = "enabled_notification_listeners"

    fun isGranted(context: Context): Boolean {
        val enabled = Settings.Secure.getString(
            context.contentResolver,
            ENABLED_NOTIFICATION_LISTENERS,
        ) ?: return false
        val component = SpotifyMediaSessionListener::class.java.name
        // ENABLED_NOTIFICATION_LISTENERS stores flattened full component names
        // ("pkg/fully.qualified.Class"), so the class tail after '/' matches
        // the fully-qualified class name. (The shortened "pkg/.ShortClass"
        // form does not occur in this setting and would not match here.)
        return enabled.split(':').any { it.substringAfterLast('/') == component }
    }
}
