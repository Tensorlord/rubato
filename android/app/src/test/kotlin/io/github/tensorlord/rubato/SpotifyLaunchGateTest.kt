package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpotifyLaunchGateTest {
    @Test
    fun launcherDeliveryIsTheOnlyOriginEligibleForAutomaticLaunch() {
        assertEquals(
            LaunchOrigin.freshLauncherStart,
            classifyLaunchOrigin(
                "android.intent.action.MAIN",
                setOf("android.intent.category.LAUNCHER"),
                null,
            ),
        )
        assertEquals(
            LaunchOrigin.quickTalk,
            classifyLaunchOrigin(QuickTalk.ACTION_QUICK_TALK, emptySet(), null),
        )
        assertEquals(
            LaunchOrigin.oauthRedirect,
            classifyLaunchOrigin("android.intent.action.VIEW", emptySet(), "io.github.tensorlord.rubato"),
        )
        assertEquals(
            LaunchOrigin.other,
            classifyLaunchOrigin("android.intent.action.MAIN", emptySet(), null),
        )
    }

    @Test
    fun aSettledVisibleEnableOpensTheAttemptOnceWhateverTheServiceResult() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }

        assertTrue(gate.finishFreshStart(visibleEnableCompleted = true))
        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun anUnsettledVisibleEnableSuppressesTheStartPermanently() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }

        assertFalse(gate.finishFreshStart(visibleEnableCompleted = false))
        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun eachActivityStartHasItsOwnDecision() {
        val first = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }
        assertTrue(first.finishFreshStart(visibleEnableCompleted = true))

        val second = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }
        assertTrue(second.decisionOpen)
        assertTrue(second.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun theDecisionIsOpenOnlyForAFreshLauncherStartUntilItIsTaken() {
        val fresh = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }
        assertTrue(fresh.decisionOpen)
        fresh.finishFreshStart(visibleEnableCompleted = true)
        assertFalse(fresh.decisionOpen)

        assertFalse(SpotifyLaunchGate().apply { deliver(LaunchOrigin.quickTalk) }.decisionOpen)
        assertFalse(SpotifyLaunchGate().apply { deliver(LaunchOrigin.other) }.decisionOpen)
    }

    @Test
    fun nonLauncherDeliveryAndRestoredStartStaySuppressed() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.quickTalk) }

        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
        assertEquals(LaunchOrigin.quickTalk, gate.classifyCurrentStart())
    }

    @Test
    fun restartRecoveryDeliveryIsSuppressed() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.other) }

        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun launcherIntentDeliveredToExistingActivityIsNotFreshAndMakesNoAttempt() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.other) }

        assertEquals(LaunchOrigin.other, gate.deliver(LaunchOrigin.freshLauncherStart))
        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun launcherTapAfterTheStartWasConsumedDoesNotOpenAnotherDecision() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }
        assertTrue(gate.finishFreshStart(visibleEnableCompleted = true))

        assertEquals(LaunchOrigin.other, gate.deliver(LaunchOrigin.freshLauncherStart))
        assertFalse(gate.finishFreshStart(visibleEnableCompleted = true))
    }

    @Test
    fun laterDeliveryDoesNotSuppressThePendingFreshStart() {
        val gate = SpotifyLaunchGate().apply { deliver(LaunchOrigin.freshLauncherStart) }

        assertEquals(LaunchOrigin.quickTalk, gate.deliver(LaunchOrigin.quickTalk))
        assertTrue(gate.finishFreshStart(visibleEnableCompleted = true))
    }
}
