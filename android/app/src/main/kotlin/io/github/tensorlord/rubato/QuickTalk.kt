package io.github.tensorlord.rubato

import android.content.Context
import io.flutter.embedding.engine.FlutterEngineCache
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * Shared plumbing for the "start tap-to-talk" entry points
 * that arrive as intents — the Quick Settings tile (QuickTalkTile) and the
 * FGS notification "Talk" action both deliver ACTION_QUICK_TALK to
 * MainActivity, which forwards here.
 *
 * Wire contract (channel "rubato/quick_talk", see the Dart side in
 * lib/voice/quick_talk_channel.dart):
 *  - [notifyCaptureRequested] sets a pending flag (always) AND invokes
 *    Dart's `talk` method when the cached engine is already running.
 *  - Dart answers `talk` by consuming the pending flag — so a tile tap is
 *    executed exactly once, whether the app was cold (flag survives until
 *    Dart consumes it at startup) or warm (invoke + consume).
 */
object QuickTalk {
    const val ACTION_QUICK_TALK = "io.github.tensorlord.rubato.action.QUICK_TALK"
    const val CHANNEL_NAME = "rubato/quick_talk"

    @Volatile
    private var pending = false

    /** Records a tap and nudges the running engine, if any. */
    fun notifyCaptureRequested() {
        pending = true
        val engine = FlutterEngineCache.getInstance()
            .get(VoiceForegroundService.ENGINE_ID) ?: return
        MethodChannel(engine.dartExecutor.binaryMessenger, CHANNEL_NAME)
            .invokeMethod("talk", null)
    }

    /** Dart → native: returns and clears the pending flag. */
    fun consumePending(): Boolean {
        val wasPending = pending
        pending = false
        return wasPending
    }

    /** Registered wherever the engine is configured (same rule as
     *  VoiceServiceChannel: once per messenger identity). */
    private var registeredMessenger: BinaryMessenger? = null

    fun register(messenger: BinaryMessenger, @Suppress("UNUSED_PARAMETER") context: Context) {
        if (registeredMessenger === messenger) return
        registeredMessenger = messenger
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                "consumePendingTalk" -> result.success(consumePending())
                else -> result.notImplemented()
            }
        }
    }
}
