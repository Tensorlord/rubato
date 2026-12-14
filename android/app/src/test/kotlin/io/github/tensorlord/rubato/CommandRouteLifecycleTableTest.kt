package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Every (state, input) pair of the route lifecycle table: the transition, or the guard that makes it impossible. */
class CommandRouteLifecycleTableTest {
    private data class Row(
        val name: String,
        val column: String,
        val setup: String,
        val actions: List<String>,
        val expectedState: String,
        val expectedTokens: List<String>,
    )

    @Test
    fun every_state_input_pair_follows_the_lifecycle_table() {
        val rows = javaClass.getResourceAsStream("/route_lifecycle_cases.yaml")!!.bufferedReader().readLines()
            .filter { it.isNotBlank() && !it.startsWith("#") }
            .map { line ->
                val fields = line.substringAfter(":").trim().split("|")
                Row(
                    line.substringBefore(":").trim(), fields[0], fields[1], fields[2].split("+"), fields[3],
                    if (fields[4] == "-") emptyList() else fields[4].split(",").sorted(),
                )
            }
        val inputs = rows.map { it.name.substringBefore(".") }.toSet()
        val columns = listOf("idle", "requested", "connected", "live", "stopping", "clearing", "unavailable")
        // 21 lifecycle inputs plus the quiet-interval and wake re-arm rows, each defined in all seven columns.
        assertEquals(23, inputs.size)
        for (input in inputs) {
            assertEquals(input, columns.toSet(), rows.filter { it.name.substringBefore(".") == input }.map { it.column }.toSet())
        }
        var executed = 0
        for (row in rows) {
            val setups = if (row.column == "idle") listOf(row.setup, row.setup.replaceFirst("idle", "released")) else listOf(row.setup)
            for (setup in setups) {
                check(row, setup)
                executed++
            }
        }
        assertTrue(executed >= 161 + 23)
    }

    private fun check(row: Row, setup: String) {
        val driver = CommandRouteDriver().setup(setup)
        val before = driver.state
        val requests = driver.platform.requests
        val clears = driver.platform.clears
        val produced = row.actions.flatMap { perform(driver, it) }
        val label = "${row.name} from $setup"
        val expectedState = if (row.expectedState == "same") before else CommandRouteState.valueOf(row.expectedState)
        assertEquals(label, expectedState, driver.state)
        assertEquals(
            label,
            row.expectedTokens,
            CommandRouteDriver.tokens(produced, driver.platform.requests - requests, driver.platform.clears - clears),
        )
        // The clear call is issued at most once per request of the app's own, never for another holder.
        assertTrue(label, driver.platform.clears <= driver.platform.requests)
    }

    private fun perform(driver: CommandRouteDriver, action: String): List<CommandRouteEffect> = when (action) {
        "noop" -> emptyList()
        "automaticStart" -> driver.step { start(CommandStartTrigger.AUTOMATIC) }
        "tap" -> driver.tap()
        "connectEdge", "foreignSco" -> driver.callback(CommunicationDeviceRead.SCO)
        "releaseEdge", "linkDrop" -> driver.callback(CommunicationDeviceRead.NOT_SCO)
        "headsetLoss" -> { driver.platform.pair = null; driver.callback(CommunicationDeviceRead.NOT_SCO) }
        "readyCue" -> driver.step { liveFrame(generation) }
        "readerExit" ->
            if (!driver.lifecycle.commandReaderReleased) driver.readerExit()
            else driver.step { otherReaderExited(OtherMicrophoneReader.WAKE) }
        "teardownExpiry" ->
            if (driver.lifecycle.otherReaderActive && driver.lifecycle.commandReaderReleased) {
                driver.fire(CommandRouteTimer.OTHER_READER_TEARDOWN)
            } else {
                driver.fire(CommandRouteTimer.TEARDOWN)
            }
        "releaseExpiry" -> driver.fire(CommandRouteTimer.RELEASE)
        "activationExpiry" -> driver.fire(CommandRouteTimer.ACTIVATION)
        "firstLiveFrameExpiry" -> driver.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        "utteranceCap" -> driver.fire(CommandRouteTimer.UTTERANCE_CAP)
        "quietExpiry" -> driver.fire(CommandRouteTimer.QUIET)
        "wakeRearmExpiry" -> driver.fire(CommandRouteTimer.WAKE_REARM)
        "wakeDetection" -> driver.step { wakeDetected() }
        "callStart" -> {
            driver.platform.device = CommunicationDeviceRead.SCO
            driver.mode(AudioModeRead.NOT_NORMAL)
        }
        "modeNormal" -> driver.mode(AudioModeRead.NORMAL)
        "callEnd" -> driver.mode(AudioModeRead.NORMAL) + driver.callback(CommunicationDeviceRead.NOT_SCO)
        "serviceStop" -> driver.step { stop() }
        "permissionLoss" -> { driver.platform.permission = false; driver.step { permissionLost() } }
        "captureEnd" -> driver.step { captureEnded(generation) }
        "cancel" -> driver.step { cancel() }
        else -> throw IllegalArgumentException("unknown action $action")
    }
}
