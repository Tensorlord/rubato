package io.github.tensorlord.rubato

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/**
 * BOOT_COMPLETED handling.
 *
 * A mic-type foreground service CANNOT be auto-started from a receiver on
 * Android 14+ (ForegroundServiceStartNotAllowedException — extended to all
 * FGS types on 15). So this receiver never starts the service; when
 * wake-word listening was active before the reboot it posts the persistent
 * "wake word stopped — tap to restart" notification. The user's tap opens
 * the app, and the service restarts from that user-initiated context
 * (exempt from the restriction).
 */
class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Intent.ACTION_BOOT_COMPLETED) return
        if (VoiceServiceAlerts.wakeWordWanted(context)) {
            VoiceServiceAlerts.postRestartReminder(context)
        }
    }
}
