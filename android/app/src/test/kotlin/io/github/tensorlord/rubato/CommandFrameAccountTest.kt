package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CommandFrameAccountTest {
    @Test
    fun a_frame_holds_data_when_any_sample_differs_from_zero_whatever_its_level() {
        assertFalse(CommandFrameAccount.holdsData(ShortArray(512)))
        assertFalse(CommandFrameAccount.holdsData(ShortArray(0)))
        assertTrue(CommandFrameAccount.holdsData(shortArrayOf(0, 0, 1)))
        assertTrue(CommandFrameAccount.holdsData(shortArrayOf(-1, 0)))
        assertTrue(CommandFrameAccount.holdsData(shortArrayOf(Short.MIN_VALUE)))
    }

    @Test
    fun the_request_to_connected_time_is_minus_one_until_connected_and_the_first_connection_counts() {
        val account = CommandFrameAccount(requestedAtMs = 1_000L)
        assertEquals(-1L, account.requestToConnectedMs())

        account.connected(1_340L)
        account.connected(9_999L)

        assertEquals(340L, account.requestToConnectedMs())
        assertEquals(60L, account.sinceConnectedMs(1_400L))
    }

    @Test
    fun the_summary_counts_zero_frames_on_each_side_of_connected_and_the_longest_run_across_it() {
        val account = CommandFrameAccount(requestedAtMs = 0L)
        // Before Connected: data, zero, zero. After: zero, data, zero, zero, zero, data.
        listOf(true, false, false).forEach { account.frame(hasData = it, afterConnected = false) }
        account.connected(250L)
        listOf(false, true, false, false, false, true).forEach { account.frame(hasData = it, afterConnected = true) }

        assertEquals(
            "ms_req_connected=250 zero_before_connected=2 zero_after_connected=4 max_zero_run=3 " +
                "frames_after_connected=6",
            account.summary(),
        )
    }

    @Test
    fun a_run_that_spans_connected_is_counted_whole() {
        val account = CommandFrameAccount(requestedAtMs = 0L)
        repeat(2) { account.frame(hasData = false, afterConnected = false) }
        account.connected(10L)
        repeat(3) { account.frame(hasData = false, afterConnected = true) }

        assertEquals(
            "ms_req_connected=10 zero_before_connected=2 zero_after_connected=3 max_zero_run=5 " +
                "frames_after_connected=3",
            account.summary(),
        )
    }

    @Test
    fun an_attempt_that_never_connected_reports_minus_one_and_no_frames_after_connected() {
        val account = CommandFrameAccount(requestedAtMs = 5L)
        account.frame(hasData = false, afterConnected = false)

        assertEquals(
            "ms_req_connected=-1 zero_before_connected=1 zero_after_connected=0 max_zero_run=1 " +
                "frames_after_connected=0",
            account.summary(),
        )
    }
}
