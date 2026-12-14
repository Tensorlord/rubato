package io.github.tensorlord.rubato

/**
 * Why a [VoiceForegroundService] instance ended, and what its destruction
 * must therefore do. Kept free of Android types so the stop path is covered
 * by JVM unit tests.
 *
 * Cause table:
 *  - user Stop (notification action or Dart `stop`): no restart reminder;
 *    Dart is told whether it requested the stop, so only its own request can
 *    be reconciled against a newer enable;
 *  - permission revocation: no reminder, Dart is told the cause;
 *  - anything else after the foreground entry (OEM or Android terminal stop):
 *    restart reminder when listening was wanted, reported as not
 *    user-initiated so Dart retires the run generation.
 */
internal class VoiceServiceTerminalState {
    /** Set by ACTION_STOP so onDestroy can tell a user stop from a kill. */
    var stoppedByUser = false
        private set

    /** Distinguishes a Dart desired-state stop from the notification Stop. */
    var stopRequestedByDart = false
        private set

    /** Prevents an OEM reminder after explicit permission loss. */
    var stoppedForPermissionRevocation = false
        private set

    /** True only after this service instance crosses startForeground. */
    var enteredForeground = false
        private set

    /** Resets terminal provenance before a start on a reused instance. */
    fun beginStart() {
        stoppedByUser = false
        stopRequestedByDart = false
        stoppedForPermissionRevocation = false
        enteredForeground = false
    }

    fun markForegroundEntered() {
        enteredForeground = true
    }

    fun markUserStop(requestedByDart: Boolean) {
        stoppedByUser = true
        stopRequestedByDart = requestedByDart
    }

    fun markPermissionRevoked() {
        stoppedForPermissionRevocation = true
    }

    /**
     * What onDestroy does. [wakeWordWanted] is the persisted flag as read at
     * destruction time (ACTION_STOP clears it first).
     */
    fun onDestroyPlan(wakeWordWanted: Boolean): DestroyPlan = DestroyPlan(
        resolvePendingStart = !enteredForeground,
        postRestartReminder = !stoppedByUser &&
            !stoppedForPermissionRevocation &&
            wakeWordWanted,
        notifyDart = enteredForeground ||
            stoppedByUser ||
            stoppedForPermissionRevocation,
        userInitiated = stoppedByUser || !wakeWordWanted,
        requestedByDart = stopRequestedByDart,
        permissionRevoked = stoppedForPermissionRevocation,
    )

    internal data class DestroyPlan(
        /** Resolve a Dart start still waiting for foreground entry as false. */
        val resolvePendingStart: Boolean,
        val postRestartReminder: Boolean,
        /** Send the serviceStopped event with the three flags below. */
        val notifyDart: Boolean,
        val userInitiated: Boolean,
        val requestedByDart: Boolean,
        val permissionRevoked: Boolean,
    )
}
