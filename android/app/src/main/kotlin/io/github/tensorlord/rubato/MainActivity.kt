package io.github.tensorlord.rubato

import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.core.content.ContextCompat
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.embedding.engine.FlutterEngineCache
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private val spotifyLaunchGate = SpotifyLaunchGate()
    private val spotifyConnector = SpotifyBackgroundConnector(
        backend = SpotifyAppRemoteBackend(this),
        delayedAction = Handler(Looper.getMainLooper()).let { handler ->
            DelayedAction { delayMillis, action -> handler.postDelayed(action, delayMillis) }
        },
    )
    private val freshStartConnection = FreshStartSpotifyConnection(
        spotifyLaunchGate,
        spotifyConnector,
        log = { line -> Log.i(SPOTIFY_CONNECT_LOG_TAG, line) },
    )
    // A tap in the visible app; hasWindowFocus() is false while another window
    // (Spotify's own view included) or the system has the focus.
    private val spotifyAuthorization =
        UserInitiatedSpotifyAuthorization(spotifyConnector) { hasWindowFocus() }

    // Attach to the voice FGS's cached engine when it exists
    // (one engine shared by UI and pipeline). The other start order: when the
    // Activity launches BEFORE the service and creates its own engine,
    // configureFlutterEngine below caches that engine under the same id, so
    // the service's later start reuses it instead of creating a second one
    // (ensureFlutterEngine no-ops when the cache already holds the id).
    override fun getCachedEngineId(): String? =
        if (FlutterEngineCache.getInstance()
                .contains(VoiceForegroundService.ENGINE_ID)
        ) {
            VoiceForegroundService.ENGINE_ID
        } else {
            super.getCachedEngineId()
        }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        // Flutter calls this on every attach, a cached engine included: the
        // same registrars as the service's engine path. Registrars that
        // remember their messenger skip it; the others replace their handler.
        EngineChannels.register(flutterEngine.dartExecutor.binaryMessenger, applicationContext)
        // Cache the Activity-created engine so the FGS reuses it — one
        // engine in both start orders.
        if (!FlutterEngineCache.getInstance()
                .contains(VoiceForegroundService.ENGINE_ID)
        ) {
            FlutterEngineCache.getInstance()
                .put(VoiceForegroundService.ENGINE_ID, flutterEngine)
        }
    }

    // The Quick Settings tile and the FGS "Talk" action
    // both launch this Activity with ACTION_QUICK_TALK. The intent is
    // forwarded to the QuickTalk bridge, which flags a pending capture and
    // nudges Dart (lib/voice/quick_talk_channel.dart) — Dart then runs the
    // same tap-to-talk capture path as the Home mic button.
    override fun onCreate(savedInstanceState: android.os.Bundle?) {
        spotifyLaunchGate.deliver(
            if (savedInstanceState == null) intent.launchOrigin() else LaunchOrigin.other,
        )
        // An engine that is already cached ran its Dart main() for an earlier
        // Activity (or for the voice service): that isolate will not start the
        // post-frame decision again for this Activity start.
        val engineWasRunning = FlutterEngineCache.getInstance()
            .contains(VoiceForegroundService.ENGINE_ID)
        super.onCreate(savedInstanceState)
        registerSpotifyLaunchChannel()
        if (engineWasRunning && spotifyLaunchGate.decisionOpen) {
            announceVisibleActivityStart()
        }
        dispatchQuickTalk(intent)
        dispatchRestartWake(intent)
    }

    // singleTask launch mode (see AndroidManifest) plus onNewIntent delivery
    // is the deep-link plumbing for the OAuth redirect (io.github.tensorlord.rubato://callback).
    // The redirect itself is received by the appauth library's
    // RedirectUriReceiverActivity (scheme wired via the appAuthRedirectScheme
    // manifest placeholder), so the flow returns through flutter_appauth's
    // activity-result listener; this override forwards any other new intents
    // (e.g. future deep links) to the Flutter engine/plugins.
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        // Not the first delivery of the app start: a launcher tap on a live
        // task is suppressed like a resume, and no decision is reopened.
        spotifyLaunchGate.deliver(intent.launchOrigin())
        dispatchQuickTalk(intent)
        dispatchRestartWake(intent)
    }

    /**
     * Binds the Spotify launch channel to this Activity on whichever engine it
     * is attached to. For a cached engine (voice service or an earlier
     * Activity) the handler of an earlier, destroyed Activity would answer;
     * the handler here replaces it.
     */
    private fun registerSpotifyLaunchChannel() {
        val messenger = flutterEngine?.dartExecutor?.binaryMessenger ?: return
        launchChannelOwner = this
        launchChannelMessenger = messenger
        MethodChannel(messenger, SPOTIFY_LAUNCH_CHANNEL)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "finishFreshStart" -> {
                        val arguments = call.arguments as? Map<*, *>
                        freshStartConnection.finishFreshStart(
                            visibleEnableCompleted =
                                arguments?.get("visibleEnableCompleted") == true,
                            foregroundServiceStarted =
                                arguments?.get("foregroundServiceStarted") == true,
                            clientId = arguments?.get("clientId") as? String ?: "",
                            redirectUri = arguments?.get("redirectUri") as? String ?: "",
                            deliver = { outcome -> result.success(outcome.wireName) },
                        )
                    }
                    "authorizeSpotifyConnection" -> {
                        val arguments = call.arguments as? Map<*, *>
                        spotifyAuthorization.authorize(
                            clientId = arguments?.get("clientId") as? String ?: "",
                            redirectUri = arguments?.get("redirectUri") as? String ?: "",
                            deliver = { outcome -> result.success(outcome.wireName) },
                        )
                    }
                    "openSpotifyForRecovery" -> result.success(openSpotifyForRecovery())
                    else -> result.notImplemented()
                }
            }
    }

    /** Tells the running Dart isolate that a new Activity start awaits its one decision. */
    private fun announceVisibleActivityStart() {
        val messenger = flutterEngine?.dartExecutor?.binaryMessenger ?: return
        MethodChannel(messenger, SPOTIFY_LAUNCH_CHANNEL)
            .invokeMethod("visibleActivityStarted", null)
    }

    override fun onDestroy() {
        // A cached engine outlives this Activity; do not leave its handler
        // (and this Activity) behind unless a newer Activity already took over.
        val messenger = launchChannelMessenger
        if (launchChannelOwner === this && messenger != null) {
            MethodChannel(messenger, SPOTIFY_LAUNCH_CHANNEL).setMethodCallHandler(null)
            launchChannelOwner = null
            launchChannelMessenger = null
        }
        super.onDestroy()
    }

    // Spotify asks callers not to hold the connection while the app is in the
    // background; the voice service does not need it.
    override fun onStop() {
        spotifyConnector.release()
        super.onStop()
    }

    override fun onResume() {
        super.onResume()
        val microphoneGranted = ContextCompat.checkSelfPermission(
            this,
            android.Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        // This is observation, not recovery. A grant must not silently revive
        // an OEM-stopped service; a denial removes a live service's mic.
        VoiceServiceChannel.notifyMicrophonePermissionRechecked(microphoneGranted)
        // Dart cancels capture and releases the service after its lease settles.
    }

    private fun dispatchQuickTalk(intent: Intent?) {
        if (intent?.action == QuickTalk.ACTION_QUICK_TALK) {
            QuickTalk.notifyCaptureRequested()
            // Consume the action so a configuration-change Activity recreate
            // does not re-fire the same tap.
            intent.action = null
        }
    }

    /** Forwards the actual visible restart-reminder tap to the cached Dart
     * engine; main() does not rerun when the Activity is reused. */
    private fun dispatchRestartWake(intent: Intent?) {
        if (intent?.action == VoiceServiceAlerts.ACTION_RESTART_WAKE) {
            VoiceServiceChannel.notifyRestartRequested()
            intent.action = null
        }
    }

    private fun Intent?.launchOrigin(): LaunchOrigin = classifyLaunchOrigin(
        action = this?.action,
        categories = this?.categories ?: emptySet(),
        dataScheme = this?.data?.scheme,
    )

    /** Recovery is always an explicit tap and never redirects to an app store. */
    private fun openSpotifyForRecovery(): Boolean = try {
        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(SPOTIFY_URI)))
        true
    } catch (_: Exception) {
        false
    }

    companion object {
        private const val SPOTIFY_LAUNCH_CHANNEL = "rubato/spotify_launch"
        private const val SPOTIFY_CONNECT_LOG_TAG = "SpotifyConnect"

        // Main thread only. The Activity whose handler currently answers the
        // Spotify launch channel, and the messenger it was registered on.
        private var launchChannelOwner: MainActivity? = null
        private var launchChannelMessenger: BinaryMessenger? = null
        private const val SPOTIFY_URI = "spotify:"
    }
}
