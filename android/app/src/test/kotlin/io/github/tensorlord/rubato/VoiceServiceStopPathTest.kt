package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Stop path of the voice foreground service: what the service reports and
 * posts when it is destroyed, per cause.
 */
class VoiceServiceStopPathTest {

    private fun enteredForeground() = VoiceServiceTerminalState().apply {
        beginStart()
        markForegroundEntered()
    }

    @Test
    fun userStopFromDartReportsProvenanceAndStaysSilent() {
        val state = enteredForeground().apply { markUserStop(requestedByDart = true) }

        // ACTION_STOP clears the wanted flag before the service is destroyed.
        val plan = state.onDestroyPlan(wakeWordWanted = false)

        assertFalse(plan.postRestartReminder)
        assertTrue(plan.notifyDart)
        assertTrue(plan.userInitiated)
        assertTrue(plan.requestedByDart)
        assertFalse(plan.permissionRevoked)
        assertFalse(plan.resolvePendingStart)
    }

    @Test
    fun notificationStopIsUserInitiatedButNotRequestedByDart() {
        val state = enteredForeground().apply { markUserStop(requestedByDart = false) }

        val plan = state.onDestroyPlan(wakeWordWanted = false)

        assertTrue(plan.userInitiated)
        assertFalse(plan.requestedByDart)
        assertFalse(plan.postRestartReminder)
    }

    @Test
    fun serviceKilledWhileListeningWantedPostsReminderAndIsNotUserInitiated() {
        val state = enteredForeground()

        val plan = state.onDestroyPlan(wakeWordWanted = true)

        assertTrue(plan.postRestartReminder)
        assertTrue(plan.notifyDart)
        assertFalse(plan.userInitiated)
        assertFalse(plan.requestedByDart)
        assertFalse(plan.permissionRevoked)
    }

    @Test
    fun serviceKilledWithNothingWantedPostsNoReminder() {
        val plan = enteredForeground().onDestroyPlan(wakeWordWanted = false)

        assertFalse(plan.postRestartReminder)
    }

    @Test
    fun permissionRevocationStopsSilentlyAndIsReported() {
        val state = enteredForeground().apply { markPermissionRevoked() }

        val plan = state.onDestroyPlan(wakeWordWanted = true)

        assertFalse(plan.postRestartReminder)
        assertTrue(plan.notifyDart)
        assertTrue(plan.permissionRevoked)
        assertFalse(plan.requestedByDart)
    }

    @Test
    fun destructionBeforeForegroundEntryResolvesThePendingStartWithoutAnEvent() {
        val state = VoiceServiceTerminalState().apply { beginStart() }

        val plan = state.onDestroyPlan(wakeWordWanted = true)

        assertTrue(plan.resolvePendingStart)
        assertFalse(plan.notifyDart)
    }

    @Test
    fun aFreshStartForgetsTheProvenanceOfTheEarlierStop() {
        val state = VoiceServiceTerminalState().apply {
            beginStart()
            markForegroundEntered()
            markUserStop(requestedByDart = true)
        }

        // The same service instance is started again by a visible user action.
        state.beginStart()
        state.markForegroundEntered()
        val plan = state.onDestroyPlan(wakeWordWanted = true)

        assertFalse(plan.userInitiated)
        assertFalse(plan.requestedByDart)
        assertTrue(plan.postRestartReminder)
    }

    @Test
    fun userStopWithoutEverEnteringForegroundIsStillReported() {
        val state = VoiceServiceTerminalState().apply {
            beginStart()
            markUserStop(requestedByDart = true)
        }

        val plan = state.onDestroyPlan(wakeWordWanted = false)

        assertTrue(plan.notifyDart)
        assertEquals(true, plan.requestedByDart)
        assertTrue(plan.resolvePendingStart)
    }
}
