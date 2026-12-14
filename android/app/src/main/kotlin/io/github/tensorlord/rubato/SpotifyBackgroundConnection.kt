package io.github.tensorlord.rubato

/**
 * How one attempt to connect to the installed Spotify app ended. The wire
 * name is what the Dart side parses; keep both lists in step.
 */
enum class SpotifyConnectOutcome(val wireName: String) {
    /** The gate declined: not a fresh launcher start, or already consumed. */
    notAttempted("notAttempted"),
    connected("connected"),
    /** The user has not (yet) approved the app, or declined the approval. */
    authorizationRequired("authorizationRequired"),
    spotifyMissing("spotifyMissing"),
    notLoggedIn("notLoggedIn"),
    offline("offline"),
    /** The installed Spotify is too old for the library. */
    unsupported("unsupported"),
    /** Android or Spotify refused to start or bind the remote service. */
    serviceRefused("serviceRefused"),
    timedOut("timedOut"),
    /** No client id in this build, so no connection was tried. */
    notConfigured("notConfigured"),
    failed("failed"),
}

/**
 * How one connection attempt may use Spotify's screen. The automatic attempt
 * of a fresh launcher start must never open Spotify: the view would be
 * blocked as a background activity start and the attempt would hang. Only the
 * attempt the user starts with a tap in the visible app may show Spotify's
 * one-time authorization view, and it gets the time to read and answer it.
 */
enum class ConnectPolicy(val showAuthorizationView: Boolean, val timeoutMillis: Long) {
    automatic(showAuthorizationView = false, timeoutMillis = 30_000L),
    userAuthorization(showAuthorizationView = true, timeoutMillis = 120_000L),
}

/**
 * The seam to the Spotify App Remote library. [connect] reports `null` on a
 * successful connection or the library's failure; [disconnect] drops a held
 * connection and is safe to call when there is none. [abandonPending] ends a
 * connection that has not been reported yet; it is separate because the
 * Activity stopping (the user is looking at Spotify's authorization view)
 * must not end an approval in progress.
 */
interface SpotifyRemoteBackend {
    fun connect(
        clientId: String,
        redirectUri: String,
        showAuthorizationView: Boolean,
        onResult: (Throwable?) -> Unit,
    )

    fun disconnect()

    fun abandonPending()
}

/** Runs [action] once after [delayMillis] on the thread that owns the callbacks. */
fun interface DelayedAction {
    fun schedule(delayMillis: Long, action: () -> Unit)
}

/**
 * One connection attempt at a time, each with exactly one result. A second
 * request while one is still open makes no attempt. The timeout drops the
 * pending connection and a connection that arrives after it is dropped at
 * once, so nothing leaves an unowned connection to Spotify behind. A release
 * requested while an automatic attempt is pending is remembered and drops that
 * attempt's connection as soon as it arrives; the approval attempt keeps its
 * connection, because the user is answering Spotify's view.
 */
class SpotifyBackgroundConnector(
    private val backend: SpotifyRemoteBackend,
    private val delayedAction: DelayedAction,
) {
    private var attemptOpen = false
    private var automaticAttemptOpen = false
    private var releaseRequestedDuringAutomaticAttempt = false

    fun connect(
        clientId: String,
        redirectUri: String,
        policy: ConnectPolicy,
        deliver: (SpotifyConnectOutcome) -> Unit,
    ) {
        if (clientId.isBlank() || redirectUri.isBlank()) {
            deliver(SpotifyConnectOutcome.notConfigured)
            return
        }
        if (attemptOpen) {
            deliver(SpotifyConnectOutcome.notAttempted)
            return
        }
        attemptOpen = true
        automaticAttemptOpen = policy == ConnectPolicy.automatic
        releaseRequestedDuringAutomaticAttempt = false
        var finished = false
        fun finish(outcome: SpotifyConnectOutcome) {
            if (finished) return
            finished = true
            attemptOpen = false
            automaticAttemptOpen = false
            deliver(outcome)
        }
        delayedAction.schedule(policy.timeoutMillis) {
            if (!finished) {
                finish(SpotifyConnectOutcome.timedOut)
                backend.abandonPending()
            }
        }
        try {
            backend.connect(clientId, redirectUri, policy.showAuthorizationView) { failure ->
                if (finished) {
                    if (failure == null) backend.disconnect()
                    return@connect
                }
                val dropLateConnection =
                    failure == null && releaseRequestedDuringAutomaticAttempt
                finish(
                    if (failure == null) SpotifyConnectOutcome.connected
                    else classifyConnectFailure(failure),
                )
                if (dropLateConnection) backend.disconnect()
            }
        } catch (_: Exception) {
            finish(SpotifyConnectOutcome.failed)
        }
    }

    /**
     * Ends a held connection, for example when the Activity stops. A pending
     * approval is left alone; a pending automatic attempt is dropped when it
     * connects.
     */
    fun release() {
        if (automaticAttemptOpen) {
            // Nothing is held while it is pending: connect() released the previous one.
            releaseRequestedDuringAutomaticAttempt = true
            return
        }
        backend.disconnect()
    }
}

/**
 * The single decision of an Activity start: the launch gate allows at most one
 * attempt per fresh launcher start, and this is the one place that turns an
 * allowed decision into a connection attempt. The attempt never shows
 * Spotify's authorization view. [foregroundServiceStarted] is not a condition;
 * it is only reported in the decision line passed to [log] (no secrets, no
 * names).
 */
class FreshStartSpotifyConnection(
    private val gate: SpotifyLaunchGate,
    private val connector: SpotifyBackgroundConnector,
    private val log: (String) -> Unit = {},
) {
    fun finishFreshStart(
        visibleEnableCompleted: Boolean,
        foregroundServiceStarted: Boolean,
        clientId: String,
        redirectUri: String,
        deliver: (SpotifyConnectOutcome) -> Unit,
    ) {
        val origin = gate.classifyCurrentStart()
        val report = { outcome: SpotifyConnectOutcome ->
            log("[spotify-connect] decision ${outcome.wireName} " +
                "(origin=${origin.name}, fgs=$foregroundServiceStarted)")
            deliver(outcome)
        }
        if (!gate.finishFreshStart(visibleEnableCompleted)) {
            report(SpotifyConnectOutcome.notAttempted)
            return
        }
        connector.connect(clientId, redirectUri, ConnectPolicy.automatic, report)
    }
}

/**
 * The attempt a user starts with a tap on the visible app: it may show
 * Spotify's one-time authorization view. It does not use the launch gate, so
 * it neither needs nor consumes the one attempt of a fresh launcher start.
 * After a successful connection the connection is released at once, since
 * only the approval is wanted.
 */
class UserInitiatedSpotifyAuthorization(
    private val connector: SpotifyBackgroundConnector,
    private val isAppInForeground: () -> Boolean,
) {
    fun authorize(
        clientId: String,
        redirectUri: String,
        deliver: (SpotifyConnectOutcome) -> Unit,
    ) {
        if (!isAppInForeground()) {
            deliver(SpotifyConnectOutcome.notAttempted)
            return
        }
        connector.connect(clientId, redirectUri, ConnectPolicy.userAuthorization) { outcome ->
            if (outcome == SpotifyConnectOutcome.connected) connector.release()
            deliver(outcome)
        }
    }
}
