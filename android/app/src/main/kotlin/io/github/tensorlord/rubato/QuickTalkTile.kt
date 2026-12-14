package io.github.tensorlord.rubato

import android.app.PendingIntent
import android.content.Intent
import android.service.quicksettings.TileService

/**
 * Quick Settings tile — tap-to-talk from anywhere.
 *
 * The tile itself never touches the mic: a tap launches MainActivity with
 * ACTION_QUICK_TALK, and Dart enters capture mode through the exact same
 * QuickTalk.pending path as the FGS notification "Talk" action.
 * singleTask + onNewIntent route the intent to the live Activity when the
 * app is already running.
 */
class QuickTalkTile : TileService() {

    override fun onClick() {
        super.onClick()
        val launch = packageManager.getLaunchIntentForPackage(packageName)
            ?.apply {
                action = QuickTalk.ACTION_QUICK_TALK
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            } ?: return
        // startActivityAndCollapse(Intent) is deprecated at API 34; the
        // PendingIntent overload is the current form (immutable +
        // FLAG_UPDATE_CURRENT so the ACTION_QUICK_TALK extras survive reuse).
        val pending = PendingIntent.getActivity(
            this,
            REQUEST_CODE_QUICK_TALK,
            launch,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        startActivityAndCollapse(pending)
    }

    private companion object {
        const val REQUEST_CODE_QUICK_TALK = 0
    }
}
