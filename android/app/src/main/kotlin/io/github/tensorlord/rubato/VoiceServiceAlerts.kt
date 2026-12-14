package io.github.tensorlord.rubato

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import androidx.core.app.NotificationCompat

/**
 * The "wake word stopped — tap to restart" alert and the
 * shared wanted-state flag.
 *
 * A mic-type FGS can NOT be (re)started from a background context on
 * Android 14+ (ForegroundServiceStartNotAllowedException; boot included). The only legal
 * recovery is a persistent notification the user taps; the tap opens
 * MainActivity, and the app then starts the service from that
 * user-initiated context.
 *
 * The wanted flag ("wake_word_wanted") is what lets [BootReceiver] and the
 * watchdog decide whether a dead service is even worth reminding about:
 * the FGS sets it on a successful start and clears it on the user's
 * explicit "Stop". Dart's wake-word setting lives in Flutter secure
 * storage, unreadable before the engine runs — this flag is the
 * boot-readable mirror, written only from the service itself.
 */
object VoiceServiceAlerts {
    const val ALERT_CHANNEL_ID = "voice_service_alerts"
    const val ALERT_NOTIFICATION_ID = 2

    private const val PREFS_NAME = "voice_service_state"
    private const val KEY_WAKE_WORD_WANTED = "wake_word_wanted"

    /** Action delivered only by the user's restart-reminder tap. */
    const val ACTION_RESTART_WAKE =
        "io.github.tensorlord.rubato.action.RESTART_WAKE"

    private fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun setWakeWordWanted(context: Context, wanted: Boolean) {
        prefs(context).edit().putBoolean(KEY_WAKE_WORD_WANTED, wanted).apply()
    }

    fun wakeWordWanted(context: Context): Boolean =
        prefs(context).getBoolean(KEY_WAKE_WORD_WANTED, false)

    private fun createAlertChannel(context: Context) {
        val channel = NotificationChannel(
            ALERT_CHANNEL_ID,
            "Voice service alerts",
            // A stopped wake word is worth a sound-free but visible alert;
            // the FGS's own ongoing channel stays IMPORTANCE_LOW.
            NotificationManager.IMPORTANCE_DEFAULT,
        )
        context.getSystemService(NotificationManager::class.java)
            .createNotificationChannel(channel)
    }

    /**
     * Posts (or re-surfaces) the persistent restart reminder. No-op when
     * POST_NOTIFICATIONS is denied — the in-app banners remain the guided
     * path then.
     */
    fun postRestartReminder(context: Context) {
        // minSdk is 24, so the framework call is available and keeps this
        // native permission guard directly testable without an AndroidX
        // implementation detail before the denial return path.
        val permissionResult = context.checkSelfPermission(
            android.Manifest.permission.POST_NOTIFICATIONS,
        )
        if (!canPostRestartReminder(permissionResult)) {
            return
        }
        createAlertChannel(context)
        val launch = context.packageManager
            .getLaunchIntentForPackage(context.packageName)
            ?.apply {
                action = ACTION_RESTART_WAKE
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
        val contentIntent = PendingIntent.getActivity(
            context,
            0,
            launch,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val notification: Notification =
            NotificationCompat.Builder(context, ALERT_CHANNEL_ID)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentTitle("Rubato")
                .setContentText("Wake word stopped — tap to restart")
                .setOngoing(true)
                .setAutoCancel(false)
                .setContentIntent(contentIntent)
                .build()
        context.getSystemService(NotificationManager::class.java)
            .notify(ALERT_NOTIFICATION_ID, notification)
    }

    /**
     * Native permission contract kept separate from Dart's notification-access
     * permission. This is exercised by the Android recovery contract test.
     */
    internal fun canPostRestartReminder(permissionResult: Int): Boolean =
        permissionResult == PackageManager.PERMISSION_GRANTED

    /** Clears the reminder once the service is running again. */
    fun cancelRestartReminder(context: Context) {
        context.getSystemService(NotificationManager::class.java)
            .cancel(ALERT_NOTIFICATION_ID)
    }
}
