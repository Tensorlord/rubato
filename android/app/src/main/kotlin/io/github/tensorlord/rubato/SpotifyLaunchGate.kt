package io.github.tensorlord.rubato

/** The source of an Activity delivery, derived only from Android intent fields. */
enum class LaunchOrigin {
    freshLauncherStart,
    quickTalk,
    oauthRedirect,
    other,
}

/**
 * Per-Activity-start policy for the one automatic Spotify background
 * connection. One gate belongs to one [MainActivity] instance, so every
 * Activity start has its own single decision, whether it created the Flutter
 * engine or attached to a cached one.
 */
class SpotifyLaunchGate {
    private var origin: LaunchOrigin = LaunchOrigin.other
    private var terminal = true
    private var delivered = false

    /**
     * Classifies an Activity delivery. Only the first delivery of an app start
     * opens the decision; a later one (onNewIntent on the existing Activity)
     * never does, so a launcher delivery there is [LaunchOrigin.other] and the
     * consumed or suppressed decision of the app start stays as it is.
     */
    fun deliver(delivery: LaunchOrigin): LaunchOrigin {
        if (delivered) {
            return if (delivery == LaunchOrigin.freshLauncherStart) {
                LaunchOrigin.other
            } else {
                delivery
            }
        }
        delivered = true
        origin = delivery
        terminal = delivery != LaunchOrigin.freshLauncherStart
        return delivery
    }

    /**
     * True while a fresh launcher start has not been decided yet. Native code
     * uses it to tell an already running Dart isolate about a new Activity
     * start; the decision itself is still taken by [finishFreshStart].
     */
    val decisionOpen: Boolean
        get() = !terminal && origin == LaunchOrigin.freshLauncherStart

    /**
     * Takes the one decision of this Activity start; a refusal or failed
     * attempt is terminal too. It does not depend on whether wake listening or
     * the microphone service started: App Remote opens no screen, so nothing
     * has to precede the Activity's own foreground-service start except that
     * the visible enable has settled (the caller waits for it).
     */
    fun finishFreshStart(visibleEnableCompleted: Boolean): Boolean {
        if (terminal) return false
        terminal = true
        return origin == LaunchOrigin.freshLauncherStart && visibleEnableCompleted
    }

    fun classifyCurrentStart(): LaunchOrigin = origin
}

/** Classifies by closed Android intent metadata; never examines user text. */
fun classifyLaunchOrigin(
    action: String?,
    categories: Set<String>,
    dataScheme: String?,
): LaunchOrigin = when {
    action == QuickTalk.ACTION_QUICK_TALK -> LaunchOrigin.quickTalk
    dataScheme == OAUTH_REDIRECT_SCHEME -> LaunchOrigin.oauthRedirect
    action == ANDROID_MAIN_ACTION && ANDROID_LAUNCHER_CATEGORY in categories ->
        LaunchOrigin.freshLauncherStart
    else -> LaunchOrigin.other
}

private const val ANDROID_MAIN_ACTION = "android.intent.action.MAIN"
private const val ANDROID_LAUNCHER_CATEGORY = "android.intent.category.LAUNCHER"
private const val OAUTH_REDIRECT_SCHEME = "io.github.tensorlord.rubato"
