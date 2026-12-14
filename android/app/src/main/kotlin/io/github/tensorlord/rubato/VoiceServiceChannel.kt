package io.github.tensorlord.rubato

import android.content.Context
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * Dart → native control channel for the voice foreground
 * service (`rubato/voice_service`):
 *  - `start` -> Boolean (the result is held until native `startForeground`
 *    succeeds; Dart only treats that acknowledgement as healthy)
 *  - `stop`  -> null (delivers ACTION_STOP to the service, so the user-stop
 *    bookkeeping runs — never a bare stopService, which onDestroy would
 *    mistake for an OEM kill and fire the restart reminder)
 *
 * Watchdog surface:
 *  - `publishPhase`         -> null (updates the foreground notification to
 *    `armed`, `processing` or `stopped`; only the phase name is read)
 *  - `isRunning`            -> Boolean (companion flag on the service)
 *  - `showRestartReminder`  -> null (resurfaces the persistent "wake word
 *    stopped — tap to restart" notification; never restarts the service
 *    itself — only user-initiated starts are legal on Android 14+)
 *
 * Registered wherever the engine is configured (MainActivity fallback path
 * and the FGS engine itself).
 */
object VoiceServiceChannel {
    const val CHANNEL_NAME = "rubato/voice_service"

    private var registeredMessenger: BinaryMessenger? = null
    private var methodChannel: MethodChannel? = null
    private var pendingStartResult: MethodChannel.Result? = null
    private var engineGeneration = 0L

    fun register(messenger: BinaryMessenger, context: Context) {
        // Same messenger-identity rule as MediaSessionChannel: a recreated
        // engine needs fresh channels.
        if (registeredMessenger === messenger) return
        completeStart(false)
        methodChannel?.setMethodCallHandler(null)
        registeredMessenger = messenger
        engineGeneration++

        methodChannel = MethodChannel(messenger, CHANNEL_NAME)
        methodChannel?.setMethodCallHandler { call, result ->
            when (call.method) {
                "start" -> {
                    val requestedStopGeneration = call.argument<Number>("stopGeneration")?.toLong()
                    if (requestedStopGeneration == null ||
                        requestedStopGeneration != VoiceServiceIdentity.stopGeneration
                    ) {
                        result.success(false)
                        return@setMethodCallHandler
                    }
                    if (!VoiceServiceIdentity.resume(requestedStopGeneration)) {
                        result.success(false)
                        return@setMethodCallHandler
                    }
                    // A planned stop already on its way to the running service would make this
                    // acknowledgement false: the start must reach a service that survives it.
                    if (VoiceServiceIdentity.startIsAlreadySatisfied(VoiceForegroundService.isRunning)) {
                        result.success(true)
                        return@setMethodCallHandler
                    }
                    pendingStartResult?.success(false)
                    pendingStartResult = result
                    try {
                        ContextCompat.startForegroundService(
                            context,
                            VoiceForegroundService.startIntent(context, requestedStopGeneration),
                        )
                    } catch (e: Exception) {
                        // Android 14+ FGS restrictions / missing permission:
                        // refuse cleanly, Dart degrades to tap-to-talk.
                        completeStart(false)
                    }
                }
                "stop" -> {
                    VoiceServiceIdentity.markPlannedStop()
                    // Route through ACTION_STOP so the service runs its
                    // user-stop bookkeeping in onStartCommand (stoppedByUser
                    // = true + wake_word_wanted cleared). A bare stopService()
                    // would skip that and onDestroy would treat the explicit
                    // user stop as an OEM kill, posting the "wake word
                    // stopped" reminder.
                    try {
                        context.startService(
                            VoiceForegroundService.stopIntent(
                                context,
                                requestedByDart = true,
                            ),
                        )
                    } catch (e: Exception) {
                        // Background-start restriction with the service already
                        // dead: clear the wanted flag so onDestroy/BootReceiver
                        // stay quiet, then stop directly.
                        VoiceServiceAlerts.setWakeWordWanted(context, false)
                        context.stopService(VoiceForegroundService.startIntent(context))
                    }
                    result.success(null)
                }
                "publishPhase" -> {
                    VoiceForegroundService.showState(
                        context,
                        notificationStateFrom(call.arguments),
                    )
                    result.success(null)
                }
                "isRunning" -> result.success(VoiceForegroundService.isRunning)
                "initialState" -> result.success(
                    mapOf(
                        "engineGeneration" to engineGeneration,
                        "serviceIdentity" to VoiceServiceIdentity.current,
                        "stoppedByUser" to VoiceServiceIdentity.stoppedByUser,
                        "stopGeneration" to VoiceServiceIdentity.stopGeneration,
                        "running" to VoiceForegroundService.isRunning,
                    ),
                )
                "showRestartReminder" -> {
                    VoiceServiceAlerts.postRestartReminder(context)
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    /** Completes an in-flight start only after native foreground entry. */
    fun notifyForegroundStarted() {
        completeStart(true)
    }

    /** Resolves a pending start when native gates reject it. */
    fun notifyForegroundStartRejected() {
        completeStart(false)
    }

    /** Propagates service loss before Dart's periodic watchdog. */
    fun notifyServiceStopped(
        userInitiated: Boolean,
        requestedByDart: Boolean,
        permissionRevoked: Boolean,
        serviceIdentity: Long? = null,
    ) {
        methodChannel?.invokeMethod(
            "serviceStopped",
            serviceStoppedArguments(
                userInitiated = userInitiated,
                requestedByDart = requestedByDart,
                permissionRevoked = permissionRevoked,
            ) + mapOf(
                "serviceIdentity" to serviceIdentity,
                "engineGeneration" to engineGeneration,
                "stopGeneration" to VoiceServiceIdentity.stopGeneration,
            ),
        )
    }

    /** Native-to-Dart payload contract for an unexpected service loss. */
    internal fun serviceStoppedArguments(
        userInitiated: Boolean,
        requestedByDart: Boolean,
        permissionRevoked: Boolean,
    ): Map<String, Any> = mapOf(
        "userInitiated" to userInitiated,
        "requestedByDart" to requestedByDart,
        "permissionRevoked" to permissionRevoked,
    )

    /** The route session runs on its own thread; channel messages go out on the platform thread. */
    internal var platformThreadPoster: (Runnable) -> Unit = { Handler(Looper.getMainLooper()).post(it) }

    /**
     * Route effects that end a capture's route hold, as the Dart lease needs them. A start that never acquired
     * the route holds nothing, so it reports `released: true` and `acquired: false`; untagged starts are not Dart
     * captures. `acquired` tells Dart whether the release (or its deadline) is evidence about the route itself.
     */
    internal fun routeSettledArguments(effect: CommandRouteEffect): Map<String, Any>? = when (effect) {
        is CommandRouteEffect.RouteSettled ->
            if (effect.captureGeneration == CommandRouteLifecycle.NO_CAPTURE) null
            else mapOf(
                "captureGeneration" to effect.captureGeneration, "released" to effect.released, "acquired" to true,
            )
        is CommandRouteEffect.RouteNotAcquired ->
            mapOf("captureGeneration" to effect.captureGeneration, "released" to true, "acquired" to false)
        else -> null
    }

    /**
     * Sink for [CommandRouteSessions.open]'s `effects`; forwards route settlement, wake re-arm offers and foreign
     * communication-device holds to the cached Dart engine. An offer only asks Dart to try a wake start again: the start itself is still admitted or
     * refused by the lifecycle at the native wake gate.
     */
    internal fun notifyRouteEffect(effect: CommandRouteEffect) {
        val (method, arguments) = when {
            effect is CommandRouteEffect.WakeRearmAllowed -> WAKE_REARM_ALLOWED_METHOD to emptyMap<String, Any>()
            effect is CommandRouteEffect.ForeignHolderChanged ->
                FOREIGN_HOLDER_CHANGED_METHOD to mapOf<String, Any>("held" to effect.held)
            else -> ROUTE_SETTLED_METHOD to (routeSettledArguments(effect) ?: return)
        }
        platformThreadPoster(Runnable {
            methodChannel?.invokeMethod(method, arguments + mapOf("engineGeneration" to engineGeneration))
        })
    }

    internal const val ROUTE_SETTLED_METHOD = "routeSettled"
    internal const val WAKE_REARM_ALLOWED_METHOD = "wakeRearmAllowed"
    internal const val FOREIGN_HOLDER_CHANGED_METHOD = "foreignHolderChanged"

    /**
     * Reads the notification state from a `publishPhase` payload. Only the
     * `phase` member is consulted; anything else fails closed to stopped.
     */
    internal fun notificationStateFrom(arguments: Any?): VoiceServiceNotificationState {
        val phase = (arguments as? Map<*, *>)?.get("phase") as? String
        return VoiceServiceNotificationState.fromWire(phase)
    }

    /** Delivers a user tap on the visible restart reminder. */
    fun notifyRestartRequested() {
        methodChannel?.invokeMethod("restartRequested", null)
    }

    /** Delivers the visible Activity's authoritative mic permission check. */
    fun notifyMicrophonePermissionRechecked(granted: Boolean) {
        methodChannel?.invokeMethod(
            "microphonePermissionRechecked",
            mapOf("granted" to granted),
        )
    }

    private fun completeStart(success: Boolean) {
        val result = pendingStartResult ?: return
        pendingStartResult = null
        result.success(success)
    }
}
