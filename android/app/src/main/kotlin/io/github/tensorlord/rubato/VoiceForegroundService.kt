package io.github.tensorlord.rubato

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.embedding.engine.FlutterEngineCache
import io.flutter.embedding.engine.dart.DartExecutor
import io.flutter.embedding.engine.plugins.util.GeneratedPluginRegister

/**
 * The mic-type foreground service of the voice pipeline, with a
 * wanted-state flag for the boot receiver, `isRunning` probe for the Dart
 * watchdog, and restart-reminder management (posted when the service dies
 * while listening is wanted, cancelled on a healthy start).
 *
 *  - Owns THE one FlutterEngine ("voice_engine" in FlutterEngineCache);
 *    MainActivity attaches with getCachedEngineId(), so UI and pipeline
 *    share one isolate. If the
 *    Activity created the engine first it cached it too — this service then
 *    reuses it (MainActivity.configureFlutterEngine caches it).
 *  - foregroundServiceType="microphone" is mandatory on Android 14+
 *    (declared in the manifest; missing type = crash).
 *  - RECORD_AUDIO must be granted BEFORE startForeground or 14+ throws
 *    SecurityException: re-checked here on every start; on denial the
 *    service refuses to start and Dart falls back to tap-to-talk.
 *  - startForeground runs immediately in onStartCommand (5-second rule).
 *  - Starts only from user-initiated contexts (app open, settings toggle,
 *    reminder tap, notification action) — BootReceiver never starts it.
 *
 */
class VoiceForegroundService : android.app.Service() {

    companion object {
        const val CHANNEL_ID = "voice_service"
        const val NOTIFICATION_ID = 1
        const val ENGINE_ID = "voice_engine"

        const val ACTION_START = "io.github.tensorlord.rubato.action.START"
        const val ACTION_STOP = "io.github.tensorlord.rubato.action.STOP"
        const val ACTION_TALK = "io.github.tensorlord.rubato.action.TALK"
        const val EXTRA_DART_REQUESTED_STOP =
            "io.github.tensorlord.rubato.extra.DART_REQUESTED_STOP"
        const val EXTRA_STOP_GENERATION = "io.github.tensorlord.rubato.extra.STOP_GENERATION"

        /** Watchdog probe: true between startForeground and onDestroy. */
        @Volatile
        var isRunning: Boolean = false
            private set

        fun startIntent(context: Context, stopGeneration: Long = VoiceServiceIdentity.stopGeneration): Intent =
            Intent(context, VoiceForegroundService::class.java).setAction(ACTION_START)
                .putExtra(EXTRA_STOP_GENERATION, stopGeneration)

        /**
         * User-stop intent: delivering ACTION_STOP through onStartCommand is
         * what runs the user-stop bookkeeping (stoppedByUser + clearing
         * wake_word_wanted). A bare stopService() bypasses it and looks like
         * an OEM kill to onDestroy.
         */
        fun stopIntent(
            context: Context,
            requestedByDart: Boolean = false,
        ): Intent = Intent(context, VoiceForegroundService::class.java)
            .setAction(ACTION_STOP)
            .putExtra(EXTRA_DART_REQUESTED_STOP, requestedByDart)

        /**
         * Builds the ongoing notification for [state]. Privacy: only the
         * state text is shown, never a transcript or reply. The content tap
         * and "Talk" are explicit user actions; a wake never launches the
         * Activity.
         */
        fun buildNotification(
            context: Context,
            state: VoiceServiceNotificationState,
        ): Notification {
            val stopAction = PendingIntent.getService(
                context,
                0,
                stopIntent(context),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            val talkAction = PendingIntent.getService(
                context,
                1,
                Intent(context, VoiceForegroundService::class.java)
                    .setAction(ACTION_TALK),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            val contentIntent = PendingIntent.getActivity(
                context,
                2,
                context.packageManager.getLaunchIntentForPackage(context.packageName)
                    ?.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            return NotificationCompat.Builder(context, CHANNEL_ID)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentTitle("Rubato")
                .setContentText(state.contentText)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(contentIntent)
                .addAction(0, "Talk", talkAction)
                .addAction(0, "Stop", stopAction)
                .build()
        }

        /** Replaces the foreground notification text while the service runs. */
        fun showState(context: Context, state: VoiceServiceNotificationState) {
            if (!isRunning) return
            context.getSystemService(NotificationManager::class.java)
                .notify(NOTIFICATION_ID, buildNotification(context, state))
        }
    }

    /** Terminal provenance: lets onDestroy tell a user stop from a kill. */
    private val terminal = VoiceServiceTerminalState()
    private var serviceIdentity: Long? = null

    override fun onBind(intent: Intent?) = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                terminal.markUserStop(
                    requestedByDart = intent.getBooleanExtra(
                        EXTRA_DART_REQUESTED_STOP,
                        false,
                    ),
                )
                VoiceServiceAlerts.setWakeWordWanted(this, false)
                val identity = serviceIdentity
                if (!terminal.stopRequestedByDart) {
                    if (VoiceServiceIdentity.requestUserStop(identity)) {
                        VoiceServiceChannel.notifyServiceStopped(
                            userInitiated = true,
                            requestedByDart = false,
                            permissionRevoked = false,
                            serviceIdentity = identity,
                        )
                    }
                    if (identity == null) stopSelf()
                    // Dart releases an active command lease before its planned stop.
                    return START_NOT_STICKY
                }
                if (identity != null && VoiceServiceIdentity.stop(identity, false)) isRunning = false
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_TALK -> {
                // "Talk" opens the app straight into capture mode:
                // the launch intent carries ACTION_QUICK_TALK,
                // the exact same intent the Quick Settings tile delivers —
                // one Dart path for both entry points.
                val launch = packageManager.getLaunchIntentForPackage(packageName)
                    ?.apply {
                        action = QuickTalk.ACTION_QUICK_TALK
                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    }
                if (launch != null) startActivity(launch)
                return START_NOT_STICKY
            }
        }

        if (intent?.action == ACTION_START &&
            intent.getLongExtra(EXTRA_STOP_GENERATION, -1L) != VoiceServiceIdentity.stopGeneration
        ) {
            VoiceServiceChannel.notifyForegroundStartRejected()
            if (!terminal.enteredForeground) stopSelf()
            return START_NOT_STICKY
        }

        // Reset terminal provenance before a fresh start on a reused service
        // instance. A new start must be a healthy foreground transition.
        terminal.beginStart()

        // RECORD_AUDIO gate (Android 14+ SecurityException guard).
        if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            // Degraded path: refuse to run as a mic FGS; tap-to-talk from
            // the foreground Activity still works, because Android lets a
            // visible Activity record without a foreground service. The
            // wanted flag stays true — the watchdog reminder guides the
            // user back for the re-grant.
            isRunning = false
            VoiceServiceChannel.notifyForegroundStartRejected()
            stopSelf()
            return START_NOT_STICKY
        }

        createNotificationChannel()
        // Starts as "stopped": Dart publishes "armed" once the wake engine
        // actually listens, so the notification never overstates.
        val notification = buildNotification(
            this,
            VoiceServiceNotificationState.STOPPED,
        )
        try {
            // ServiceCompat, not the platform 3-arg overload: that one is
            // API 29+ and would NoSuchMethodError on minSdk 24 devices;
            // ServiceCompat dispatches to the 2-arg call below API 29.
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
            )
        } catch (e: SecurityException) {
            // Permission revoked between check and start — degrade.
            isRunning = false
            VoiceServiceChannel.notifyForegroundStartRejected()
            stopSelf()
            return START_NOT_STICKY
        }

        isRunning = true
        terminal.markForegroundEntered()
        serviceIdentity = VoiceServiceIdentity.started()
        VoiceServiceAlerts.setWakeWordWanted(this, true)
        VoiceServiceAlerts.cancelRestartReminder(this)
        VoiceServiceChannel.notifyForegroundStarted()
        ensureFlutterEngine()
        return START_NOT_STICKY
    }

    /**
     * Creates and caches the one engine on first start; later starts reuse
     * it. Registers plugins and the app's channels (EngineChannels, the same
     * list MainActivity.configureFlutterEngine registers) before Dart starts,
     * so an engine without an Activity answers every channel. Today Dart
     * starts the service from an engine the Activity already cached, so this
     * creation branch is the fallback for a start with no engine running.
     */
    private fun ensureFlutterEngine() {
        if (FlutterEngineCache.getInstance().contains(ENGINE_ID)) return

        val engine = FlutterEngine(applicationContext)
        GeneratedPluginRegister.registerGeneratedPlugins(engine)
        EngineChannels.register(engine.dartExecutor.binaryMessenger, applicationContext)
        engine.dartExecutor.executeDartEntrypoint(
            DartExecutor.DartEntrypoint.createDefault(),
        )
        FlutterEngineCache.getInstance().put(ENGINE_ID, engine)
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Voice service",
            NotificationManager.IMPORTANCE_LOW,
        )
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    override fun onDestroy() {
        val identity = serviceIdentity
        val wasCurrent = identity != null && VoiceServiceIdentity.stop(identity, false)
        if (wasCurrent) isRunning = false
        val plan = terminal.onDestroyPlan(VoiceServiceAlerts.wakeWordWanted(this))
        if (plan.resolvePendingStart) {
            // Resolve a pending Dart start when Android destroys the service
            // before startForeground can acknowledge microphone health.
            VoiceServiceChannel.notifyForegroundStartRejected()
        }
        // OEM service kill with the process still alive: resurface the
        // restart reminder immediately (the Dart watchdog covers the same
        // case at its 5-minute cadence; a full process kill leaves only the
        // boot receiver's reminder). A user "Stop" never reminds.
        if (plan.postRestartReminder) {
            VoiceServiceAlerts.postRestartReminder(this)
        }
        if (plan.notifyDart) {
            VoiceServiceChannel.notifyServiceStopped(
                userInitiated = plan.userInitiated,
                requestedByDart = plan.requestedByDart,
                permissionRevoked = plan.permissionRevoked,
                serviceIdentity = identity,
            )
        }
        // The cached engine outlives the service: a restart reuses it, and
        // an attached Activity needs it alive.
        super.onDestroy()
    }
}
