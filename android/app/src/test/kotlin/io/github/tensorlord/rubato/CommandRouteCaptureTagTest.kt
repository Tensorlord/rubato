package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The caller's capture identity must come back on the one effect that ends its route hold: a settlement when the
 * start acquired the route, otherwise a not-acquired notice. The two generation counters stay independent.
 */
class CommandRouteCaptureTagTest {
    private fun driver() = CommandRouteDriver().also { it.step { initialSnapshot() } }

    private fun CommandRouteDriver.holdTerminals(): List<CommandRouteEffect> =
        effects.filter { it is CommandRouteEffect.RouteSettled || it is CommandRouteEffect.RouteNotAcquired }

    private fun CommandRouteDriver.connected(capture: Long) {
        tap(capture)
        verified()
        callback(CommunicationDeviceRead.SCO)
    }

    @Test
    fun an_acquired_start_settles_released_with_its_own_tag() {
        val d = driver()
        d.connected(7)
        d.step { captureEnded(generation) }
        d.readerExit()
        d.callback(CommunicationDeviceRead.NOT_SCO)
        d.finished()
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteSettled(1, true, 7)), d.holdTerminals())
    }

    @Test
    fun the_release_deadline_settles_unavailable_with_the_same_tag() {
        val d = driver()
        d.connected(7)
        d.step { captureEnded(generation) }
        d.readerExit()
        d.finished()
        d.fire(CommandRouteTimer.RELEASE)
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteSettled(1, false, 7)), d.holdTerminals())
    }

    @Test
    fun a_start_without_a_unique_pair_holds_no_route() {
        val d = driver()
        d.platform.pair = null
        d.tap(7)
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteNotAcquired(7)), d.holdTerminals())
        assertTrue(d.effects.contains(CommandRouteEffect.UseBuiltInCommandPath))
    }

    @Test
    fun a_start_refused_at_the_idle_gate_holds_no_route() {
        val d = driver()
        d.platform.permission = false
        d.tap(7)
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteNotAcquired(7)), d.holdTerminals())
    }

    @Test
    fun a_start_dropped_during_the_busy_span_releases_only_its_own_tag() {
        val d = driver()
        d.connected(7)
        d.tap(8)
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteNotAcquired(8)), d.holdTerminals())
        d.step { captureEnded(generation) }
        d.readerExit()
        d.callback(CommunicationDeviceRead.NOT_SCO)
        assertEquals(CommandRouteEffect.RouteSettled(1, true, 7), d.holdTerminals().last())
    }

    @Test
    fun a_cancelled_pending_start_holds_no_route() {
        val d = driver()
        d.wakeListening()
        d.tap(7)
        assertTrue(d.holdTerminals().isEmpty())
        d.step { cancel() }
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteNotAcquired(7)), d.holdTerminals())
    }

    @Test
    fun a_queued_start_takes_the_next_acquisition_after_release() {
        val d = driver()
        d.connected(7)
        d.step { cancel() }
        d.finished()
        d.readerExit()
        d.tap(8)
        assertTrue(d.holdTerminals().isEmpty())
        d.callback(CommunicationDeviceRead.NOT_SCO)
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteSettled(1, true, 7)), d.holdTerminals())
        d.verified()
        d.callback(CommunicationDeviceRead.SCO)
        d.step { captureEnded(generation) }
        d.readerExit()
        d.callback(CommunicationDeviceRead.NOT_SCO)
        assertEquals(CommandRouteEffect.RouteSettled(2, true, 8), d.holdTerminals().last())
    }

    @Test
    fun a_queued_start_that_misses_the_release_deadline_holds_no_route() {
        val d = driver()
        d.connected(7)
        d.step { cancel() }
        d.finished()
        d.readerExit()
        d.tap(8)
        d.fire(CommandRouteTimer.RELEASE)
        assertEquals(
            listOf<CommandRouteEffect>(
                CommandRouteEffect.RouteSettled(1, false, 7),
                CommandRouteEffect.RouteNotAcquired(8),
            ),
            d.holdTerminals(),
        )
    }

    @Test
    fun a_cancelled_queued_start_holds_no_route() {
        val d = driver()
        d.connected(7)
        d.step { cancel() }
        d.finished()
        d.readerExit()
        d.tap(8)
        d.step { cancel() }
        assertEquals(listOf<CommandRouteEffect>(CommandRouteEffect.RouteNotAcquired(8)), d.holdTerminals())
    }

    @Test
    fun an_untagged_start_adds_no_tag_effects() {
        val d = driver()
        d.connected(CommandRouteLifecycle.NO_CAPTURE)
        d.step { captureEnded(generation) }
        d.readerExit()
        d.callback(CommunicationDeviceRead.NOT_SCO)
        assertEquals(
            listOf<CommandRouteEffect>(CommandRouteEffect.RouteSettled(1, true, CommandRouteLifecycle.NO_CAPTURE)),
            d.holdTerminals(),
        )
        assertTrue(d.effects.none { it is CommandRouteEffect.RouteNotAcquired })
    }
}
