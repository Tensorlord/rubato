package io.github.tensorlord.rubato

import com.spotify.android.appremote.api.error.AuthenticationFailedException
import com.spotify.android.appremote.api.error.CouldNotFindSpotifyApp
import com.spotify.android.appremote.api.error.NotLoggedInException
import com.spotify.android.appremote.api.error.OfflineModeException
import com.spotify.android.appremote.api.error.SpotifyConnectionTerminatedException
import com.spotify.android.appremote.api.error.SpotifyRemoteServiceException
import com.spotify.android.appremote.api.error.UnsupportedFeatureVersionException
import com.spotify.android.appremote.api.error.UserNotAuthorizedException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

private const val CLIENT_ID = "client"
private const val REDIRECT_URI = "app://callback"

private class FakeBackend : SpotifyRemoteBackend {
    var connectCalls = 0
    var disconnectCalls = 0
    var abandonCalls = 0
    val shownAuthorizationView = mutableListOf<Boolean>()
    private var pending: ((Throwable?) -> Unit)? = null

    override fun connect(
        clientId: String,
        redirectUri: String,
        showAuthorizationView: Boolean,
        onResult: (Throwable?) -> Unit,
    ) {
        connectCalls++
        shownAuthorizationView += showAuthorizationView
        pending = onResult
    }

    override fun disconnect() {
        disconnectCalls++
    }

    override fun abandonPending() {
        abandonCalls++
    }

    fun answer(failure: Throwable?) = pending!!.invoke(failure)
}

private class ManualClock : DelayedAction {
    private var action: (() -> Unit)? = null
    var scheduledDelay: Long? = null

    override fun schedule(delayMillis: Long, action: () -> Unit) {
        scheduledDelay = delayMillis
        this.action = action
    }

    fun fire() = action!!.invoke()
}

class SpotifyBackgroundConnectionTest {
    private val backend = FakeBackend()
    private val clock = ManualClock()
    private val connector = SpotifyBackgroundConnector(backend, clock)
    private val delivered = mutableListOf<SpotifyConnectOutcome>()

    private fun connectAutomatically() =
        connector.connect(CLIENT_ID, REDIRECT_URI, ConnectPolicy.automatic) { delivered += it }

    @Test
    fun connectedConnectionIsReportedOnceAndStaysHeld() {
        connectAutomatically()

        backend.answer(null)
        clock.fire()

        assertEquals(listOf(SpotifyConnectOutcome.connected), delivered)
        assertEquals(0, backend.disconnectCalls)
        assertEquals(ConnectPolicy.automatic.timeoutMillis, clock.scheduledDelay)
    }

    @Test
    fun failureIsClassifiedAndTheTimeoutDoesNotReportAgain() {
        connectAutomatically()

        backend.answer(UserNotAuthorizedException("declined", null))
        clock.fire()

        assertEquals(listOf(SpotifyConnectOutcome.authorizationRequired), delivered)
        assertEquals(0, backend.abandonCalls)
    }

    @Test
    fun timeoutIsReportedThePendingConnectionIsAbandonedAndALateConnectionIsDropped() {
        connectAutomatically()

        clock.fire()
        backend.answer(null)

        assertEquals(listOf(SpotifyConnectOutcome.timedOut), delivered)
        assertEquals(1, backend.abandonCalls)
        assertEquals(1, backend.disconnectCalls)
    }

    @Test
    fun anAttemptWhileAnotherIsOpenMakesNoSecondConnection() {
        connectAutomatically()
        connector.connect(CLIENT_ID, REDIRECT_URI, ConnectPolicy.userAuthorization) {
            delivered += it
        }

        assertEquals(1, backend.connectCalls)
        assertEquals(listOf(SpotifyConnectOutcome.notAttempted), delivered)

        backend.answer(null)
        connector.connect(CLIENT_ID, REDIRECT_URI, ConnectPolicy.userAuthorization) {
            delivered += it
        }

        assertEquals(2, backend.connectCalls)
    }

    @Test
    fun releaseWithAnApprovalPendingDoesNotAbandonIt() {
        connector.connect(CLIENT_ID, REDIRECT_URI, ConnectPolicy.userAuthorization) {
            delivered += it
        }

        connector.release()

        assertEquals(0, backend.abandonCalls)
        assertTrue(delivered.isEmpty())
    }

    @Test
    fun releaseWhileAnAutomaticAttemptIsPendingDropsTheLateConnection() {
        connectAutomatically()

        connector.release()
        // The backend holds nothing yet, so a disconnect now would be a no-op.
        assertEquals(0, backend.disconnectCalls)
        backend.answer(null)

        assertEquals(listOf(SpotifyConnectOutcome.connected), delivered)
        assertEquals(1, backend.disconnectCalls)
        assertEquals(0, backend.abandonCalls)
    }

    @Test
    fun releaseWhileAnAutomaticAttemptIsPendingDoesNotDisconnectAFailedAttempt() {
        connectAutomatically()

        connector.release()
        backend.answer(UserNotAuthorizedException("declined", null))

        assertEquals(listOf(SpotifyConnectOutcome.authorizationRequired), delivered)
        assertEquals(0, backend.disconnectCalls)
    }

    @Test
    fun releaseWhileAnApprovalIsPendingKeepsTheConnectionThatFollows() {
        connector.connect(CLIENT_ID, REDIRECT_URI, ConnectPolicy.userAuthorization) {
            delivered += it
        }

        connector.release()
        val disconnectsAfterRelease = backend.disconnectCalls
        backend.answer(null)

        assertEquals(listOf(SpotifyConnectOutcome.connected), delivered)
        assertEquals(disconnectsAfterRelease, backend.disconnectCalls)
    }

    @Test
    fun aReleaseBeforeAnAutomaticAttemptDoesNotAffectTheNextAttempt() {
        connector.release()
        val disconnectsAfterRelease = backend.disconnectCalls

        connectAutomatically()
        backend.answer(null)

        assertEquals(listOf(SpotifyConnectOutcome.connected), delivered)
        assertEquals(disconnectsAfterRelease, backend.disconnectCalls)
    }

    @Test
    fun blankClientIdOrRedirectUriTriesNothing() {
        connector.connect("", REDIRECT_URI, ConnectPolicy.automatic) { delivered += it }
        connector.connect(CLIENT_ID, " ", ConnectPolicy.automatic) { delivered += it }

        assertEquals(
            listOf(SpotifyConnectOutcome.notConfigured, SpotifyConnectOutcome.notConfigured),
            delivered,
        )
        assertEquals(0, backend.connectCalls)
    }

    @Test
    fun onlyTheUserInitiatedPolicyMayShowSpotifysAuthorizationView() {
        assertEquals(false, ConnectPolicy.automatic.showAuthorizationView)
        assertEquals(true, ConnectPolicy.userAuthorization.showAuthorizationView)
        assertTrue(
            ConnectPolicy.userAuthorization.timeoutMillis > ConnectPolicy.automatic.timeoutMillis,
        )
    }

    @Test
    fun releaseDropsTheHeldConnection() {
        connector.release()

        assertEquals(1, backend.disconnectCalls)
    }

    @Test
    fun libraryFailuresMapToAppOutcomes() {
        val cases = mapOf<Throwable, SpotifyConnectOutcome>(
            UserNotAuthorizedException("x", null) to SpotifyConnectOutcome.authorizationRequired,
            AuthenticationFailedException("x", null) to SpotifyConnectOutcome.authorizationRequired,
            CouldNotFindSpotifyApp() to SpotifyConnectOutcome.spotifyMissing,
            NotLoggedInException("x", null) to SpotifyConnectOutcome.notLoggedIn,
            OfflineModeException("x", null) to SpotifyConnectOutcome.offline,
            UnsupportedFeatureVersionException("x", null) to SpotifyConnectOutcome.unsupported,
            SpotifyRemoteServiceException("x", null) to SpotifyConnectOutcome.serviceRefused,
            SpotifyConnectionTerminatedException() to SpotifyConnectOutcome.failed,
            IllegalStateException("x") to SpotifyConnectOutcome.failed,
        )

        for ((failure, expected) in cases) {
            assertEquals(failure.javaClass.simpleName, expected, classifyConnectFailure(failure))
        }
    }
}

class FreshStartSpotifyConnectionTest {
    private val backend = FakeBackend()
    private val gate = SpotifyLaunchGate()
    private val connection = FreshStartSpotifyConnection(
        gate,
        SpotifyBackgroundConnector(backend, ManualClock()),
    )
    private val delivered = mutableListOf<SpotifyConnectOutcome>()

    private fun finish(enabled: Boolean = true, started: Boolean = true) =
        connection.finishFreshStart(enabled, started, CLIENT_ID, REDIRECT_URI) { delivered += it }

    @Test
    fun freshLauncherStartMakesExactlyOneConnectionAttemptWithoutTheAuthorizationView() {
        gate.deliver(LaunchOrigin.freshLauncherStart)

        finish()
        backend.answer(null)
        finish()

        assertEquals(1, backend.connectCalls)
        assertEquals(listOf(false), backend.shownAuthorizationView)
        assertEquals(
            listOf(SpotifyConnectOutcome.connected, SpotifyConnectOutcome.notAttempted),
            delivered,
        )
    }

    @Test
    fun aFailedAttemptIsNotRetriedWithinTheSameAppStart() {
        gate.deliver(LaunchOrigin.freshLauncherStart)

        finish()
        backend.answer(CouldNotFindSpotifyApp())
        finish()

        assertEquals(1, backend.connectCalls)
        assertEquals(SpotifyConnectOutcome.notAttempted, delivered.last())
    }

    @Test
    fun anAuthorizationRequiredAnswerEndsTheAttemptAndOpensNoView() {
        gate.deliver(LaunchOrigin.freshLauncherStart)

        finish()
        backend.answer(UserNotAuthorizedException("not approved", null))
        finish()

        assertEquals(1, backend.connectCalls)
        assertEquals(listOf(false), backend.shownAuthorizationView)
        assertEquals(
            listOf(
                SpotifyConnectOutcome.authorizationRequired,
                SpotifyConnectOutcome.notAttempted,
            ),
            delivered,
        )
    }

    @Test
    fun aStartWithoutTheForegroundServiceMakesExactlyOneAutomaticAttempt() {
        gate.deliver(LaunchOrigin.freshLauncherStart)

        finish(started = false)
        backend.answer(null)
        finish(started = false)

        assertEquals(1, backend.connectCalls)
        assertEquals(listOf(false), backend.shownAuthorizationView)
        assertEquals(
            listOf(SpotifyConnectOutcome.connected, SpotifyConnectOutcome.notAttempted),
            delivered,
        )
    }

    @Test
    fun otherOriginsAndAnUnsettledEnableMakeNoAttempt() {
        gate.deliver(LaunchOrigin.quickTalk)
        finish()
        assertEquals(0, backend.connectCalls)

        val unsettledGate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }
        val unsettled = FreshStartSpotifyConnection(
            unsettledGate,
            SpotifyBackgroundConnector(backend, ManualClock()),
        )
        unsettled.finishFreshStart(false, true, CLIENT_ID, REDIRECT_URI) { delivered += it }
        unsettled.finishFreshStart(true, true, CLIENT_ID, REDIRECT_URI) { delivered += it }

        assertEquals(0, backend.connectCalls)
        assertTrue(delivered.all { it == SpotifyConnectOutcome.notAttempted })
    }
}

class UserInitiatedSpotifyAuthorizationTest {
    private val backend = FakeBackend()
    private val gate = SpotifyLaunchGate()
    private val connector = SpotifyBackgroundConnector(backend, ManualClock())
    private var foreground = true
    private val authorization = UserInitiatedSpotifyAuthorization(connector) { foreground }
    private val delivered = mutableListOf<SpotifyConnectOutcome>()

    private fun authorize() = authorization.authorize(CLIENT_ID, REDIRECT_URI) { delivered += it }

    @Test
    fun aTapInTheVisibleAppMakesOneConnectionThatMayShowTheAuthorizationView() {
        authorize()
        backend.answer(null)

        assertEquals(1, backend.connectCalls)
        assertEquals(listOf(true), backend.shownAuthorizationView)
        assertEquals(listOf(SpotifyConnectOutcome.connected), delivered)
    }

    @Test
    fun theApprovedConnectionIsReleasedAtOnce() {
        authorize()
        backend.answer(null)

        assertEquals(1, backend.disconnectCalls)
    }

    @Test
    fun aDeclinedApprovalIsReportedAndHoldsNothing() {
        authorize()
        backend.answer(UserNotAuthorizedException("declined", null))

        assertEquals(listOf(SpotifyConnectOutcome.authorizationRequired), delivered)
        assertEquals(0, backend.disconnectCalls)
    }

    @Test
    fun withoutTheAppInTheForegroundNothingIsTried() {
        foreground = false

        authorize()

        assertEquals(0, backend.connectCalls)
        assertEquals(listOf(SpotifyConnectOutcome.notAttempted), delivered)
    }

    @Test
    fun theApprovalStepDoesNotConsumeTheOneAttemptOfAFreshLauncherStart() {
        val freshStart = FreshStartSpotifyConnection(gate, connector)
        gate.deliver(LaunchOrigin.freshLauncherStart)

        authorize()
        backend.answer(UserNotAuthorizedException("declined", null))
        freshStart.finishFreshStart(true, true, CLIENT_ID, REDIRECT_URI) { delivered += it }

        assertEquals(listOf(true, false), backend.shownAuthorizationView)
    }
}

class ServiceBindFlagsTest {
    // BIND_AUTO_CREATE (1) or BIND_IMPORTANT (64), as the library passes them.
    private val libraryFlags = 65

    // Context.BIND_ALLOW_ACTIVITY_STARTS, public since API 34.
    private val allowActivityStarts = 512

    @Test
    fun theFlagIsAddedOnlyForTheApprovalStepOnAndroid14AndLater() {
        assertEquals(libraryFlags or allowActivityStarts, serviceBindFlags(libraryFlags, true, 34))
        assertEquals(libraryFlags or allowActivityStarts, serviceBindFlags(libraryFlags, true, 36))
        assertEquals(libraryFlags, serviceBindFlags(libraryFlags, true, 33))
        assertEquals(libraryFlags, serviceBindFlags(libraryFlags, false, 36))
    }
}
