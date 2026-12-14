package io.github.tensorlord.rubato

import io.github.tensorlord.rubato.CommandRouteState.CLEARING
import io.github.tensorlord.rubato.CommandRouteState.CONNECTED
import io.github.tensorlord.rubato.CommandRouteState.IDLE
import io.github.tensorlord.rubato.CommandRouteState.LIVE
import io.github.tensorlord.rubato.CommandRouteState.RELEASED
import io.github.tensorlord.rubato.CommandRouteState.REQUESTED
import io.github.tensorlord.rubato.CommandRouteState.STOPPING
import io.github.tensorlord.rubato.CommandRouteState.UNAVAILABLE
import io.github.tensorlord.rubato.CommunicationDeviceRead.NOT_SCO
import io.github.tensorlord.rubato.CommunicationDeviceRead.SCO
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Named fixtures of the route lifecycle. */
class CommandRouteLifecycleScenarioTest {
    private val drivers = mutableListOf<CommandRouteDriver>()

    private fun from(setup: String) = CommandRouteDriver().setup(setup).also { drivers += it }
    private fun tokens(effects: List<CommandRouteEffect>) = effects.map(CommandRouteDriver::token).sorted()
    private fun ended(outcome: CommandOutcome, reason: CommandUnavailableReason? = null) =
        CommandRouteEffect.CommandEnded(outcome, reason)
    private fun unavailable(reason: CommandUnavailableReason) = ended(CommandOutcome.UNAVAILABLE, reason)

    @After
    fun clearIsNeverIssuedWithoutTheAppsOwnRequest() {
        for (driver in drivers) assertTrue(driver.platform.clears <= driver.platform.requests)
    }

    @Test
    fun idle_gate_refusal_requests_nothing_on_an_sco_read() {
        val d = from("idle")
        d.platform.device = SCO
        assertEquals(listOf(unavailable(CommandUnavailableReason.IDLE_GATE_SCO)), d.tap())
        assertEquals(IDLE, d.state)
        assertEquals(0, d.platform.requests)
        d.finished()
        d.platform.device = NOT_SCO
        assertEquals(listOf("request", "startRecorder"), d.observe { tap() })
        assertEquals(REQUESTED, d.state)
    }

    @Test
    fun connect_edge_never_arriving_ends_in_the_verified_quiet_interval_fallback_without_release() {
        val d = from("requested")
        assertEquals(routeFixtureDeadlines().routeActivationMs, d.scheduled.getValue(CommandRouteTimer.ACTIVATION).first)
        val expiry = d.fire(CommandRouteTimer.ACTIVATION)
        assertEquals(listOf("ended:unavailable", "stopReader"), tokens(expiry))
        assertTrue(expiry.contains(unavailable(CommandUnavailableReason.ACTIVATION_EXPIRED)))
        assertEquals(emptyList<String>(), d.observe { finished() })
        assertEquals(listOf("clear"), d.observe { readerExit() })
        assertEquals(CLEARING, d.state)
        assertEquals(routeFixtureDeadlines().routeQuietIntervalMs, d.scheduled.getValue(CommandRouteTimer.QUIET).first)
        // A not-SCO callback after the clear is no release edge when no SCO read happened since the request.
        assertEquals(emptyList<String>(), d.observe { callback(NOT_SCO) })
        assertEquals(CLEARING, d.state)
        assertEquals(listOf("fallback"), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(listOf("fallbackAdmitted"), d.observe { step { fallbackVerified(InputKindVerification.VERIFIED) } })
        assertEquals(listOf("settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(1, d.platform.requests)
    }

    /** Only a recorder verified as built-in may take the fallback: Mismatch and Unverifiable refuse it. */
    @Test
    fun quiet_interval_fallback_is_allowed_only_with_a_verified_built_in_recorder() {
        val expected = mapOf(
            InputKindVerification.VERIFIED to listOf(CommandRouteEffect.PhoneFallbackAdmitted(1)),
            InputKindVerification.MISMATCH to
                listOf(CommandRouteEffect.StopPhoneFallback, unavailable(CommandUnavailableReason.FALLBACK_UNVERIFIED)),
            InputKindVerification.UNVERIFIABLE to
                listOf(CommandRouteEffect.StopPhoneFallback, unavailable(CommandUnavailableReason.FALLBACK_UNVERIFIED)),
        )
        for ((verification, outcome) in expected) {
            val d = from("clearingAfterActivationExpiry")
            assertEquals(listOf("fallback"), d.observe { fire(CommandRouteTimer.QUIET) })
            assertEquals(verification.name, outcome, d.step { fallbackVerified(verification) })
            // The route stays Unavailable either way; the quiet interval never establishes Released.
            assertEquals(verification.name, UNAVAILABLE, d.state)
        }
    }

    @Test
    fun a_fallback_reader_that_exits_before_verification_ends_unavailable() {
        val d = from("clearingAfterActivationExpiry")
        d.fire(CommandRouteTimer.QUIET)
        assertEquals(
            listOf(unavailable(CommandUnavailableReason.FALLBACK_UNVERIFIED)),
            d.step { otherReaderExited(OtherMicrophoneReader.PHONE_FALLBACK) },
        )
    }

    @Test
    fun quiet_interval_fallback_waits_for_every_earlier_reader_to_exit() {
        val d = from("requested")
        d.fire(CommandRouteTimer.ACTIVATION)
        d.finished()
        d.fire(CommandRouteTimer.TEARDOWN)
        assertEquals(CLEARING, d.state)
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(CLEARING, d.state)
        assertEquals(listOf("fallback"), d.observe { readerExit() })
        assertEquals(UNAVAILABLE, d.state)
    }

    @Test
    fun quiet_interval_fallback_keeps_the_mode_guard_and_lapses_at_the_release_expiry() {
        val d = from("clearingAfterActivationExpiry")
        d.platform.mode = AudioModeRead.NOT_NORMAL
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(CLEARING, d.state)
        assertEquals(listOf("settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        d.platform.mode = AudioModeRead.NORMAL
        assertEquals(emptyList<String>(), d.observe { finished() })
    }

    @Test
    fun quiet_interval_fallback_waits_for_the_end_of_the_busy_span() {
        val d = from("requested")
        d.fire(CommandRouteTimer.ACTIVATION)
        d.readerExit()
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(CLEARING, d.state)
        assertEquals(listOf("fallback"), d.observe { finished() })
        assertEquals(UNAVAILABLE, d.state)
    }

    @Test
    fun a_queued_start_refuses_the_quiet_interval_fallback() {
        val d = from("clearingAfterActivationExpiry")
        assertEquals(emptyList<String>(), d.observe { tap() })
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(CLEARING, d.state)
        val expiry = d.fire(CommandRouteTimer.RELEASE)
        assertEquals(listOf("ended:unavailable", "settledUnavailable"), tokens(expiry))
        assertTrue(expiry.contains(unavailable(CommandUnavailableReason.RELEASE_UNCONFIRMED)))
        assertEquals(1, d.platform.requests)
    }

    @Test
    fun forced_activation_expiry_with_a_late_connect_falls_back_after_the_release_edge() {
        val d = from("idle")
        d.tap()
        d.fire(CommandRouteTimer.ACTIVATION)
        d.finished()
        d.readerExit()
        assertEquals(emptyList<String>(), d.observe { callback(SCO) })
        assertEquals(CLEARING, d.state)
        // After an SCO read the quiet interval no longer applies: the release edge decides.
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.QUIET) })
        assertEquals(listOf("fallback", "settledReleased"), d.observe { callback(NOT_SCO) })
        assertEquals(RELEASED, d.state)
        assertEquals(listOf("fallbackAdmitted"), d.observe { step { fallbackVerified(InputKindVerification.VERIFIED) } })
    }

    @Test
    fun first_live_frame_expiry_ends_unavailable_and_offers_the_verified_phone_fallback_once_released() {
        val d = from("requested")
        assertEquals(routeFixtureDeadlines().firstLiveFrameMs, d.scheduled.getValue(CommandRouteTimer.FIRST_LIVE_FRAME).first)
        d.callback(SCO)
        assertEquals(CONNECTED, d.state)
        assertEquals(
            listOf(unavailable(CommandUnavailableReason.NO_LIVE_AUDIO), CommandRouteEffect.StopCommandReader(1)),
            d.fire(CommandRouteTimer.FIRST_LIVE_FRAME),
        )
        d.finished()
        d.readerExit()
        assertEquals(listOf("fallback", "settledReleased"), d.observe { callback(NOT_SCO) })
        assertEquals(
            listOf("ended:unavailable", "stopFallback"),
            d.observe { step { fallbackVerified(InputKindVerification.UNVERIFIABLE) } },
        )
    }

    @Test
    fun first_live_frame_expiry_without_release_drops_the_fallback_offer() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        d.finished()
        d.readerExit()
        assertEquals(listOf("settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        // A late release edge settles the route; the lapsed offer starts no capture.
        assertEquals(listOf("settledReleased", "wakeRearm"), d.observe { callback(NOT_SCO) })
    }

    /**
     * Dart sends an explicit tap while its microphone-release block has no settlement to wait for.
     * The idle gate is what keeps a second owner out: it refuses the start while the reader of the unavailable
     * route runs, and admits it once that reader exited, with no release edge ever arriving.
     */
    @Test
    fun an_explicit_start_in_unavailable_is_admitted_only_after_the_command_reader_exited_without_a_release_edge() {
        val d = from("unavailableReaderUnreleased")
        d.finished()
        assertEquals(listOf(unavailable(CommandUnavailableReason.MICROPHONE_OWNER), CommandRouteEffect.RouteNotAcquired(7)), d.tap(7))
        d.finished()
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(1, d.platform.requests)

        d.readerExit()
        assertEquals(UNAVAILABLE, d.state)
        d.platform.device = NOT_SCO
        assertEquals(listOf("request", "startRecorder"), d.observe { tap(8) })
        assertEquals(REQUESTED, d.state)
    }

    @Test
    fun an_explicit_start_while_the_cancelled_phone_fallback_reader_runs_waits_for_its_exit_and_then_starts() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        d.finished()
        d.readerExit()
        assertEquals(listOf("fallback", "settledReleased"), d.observe { callback(NOT_SCO) })
        assertEquals(listOf("fallbackAdmitted"), d.observe { step { fallbackVerified(InputKindVerification.VERIFIED) } })
        // Dart cancelled the fallback capture; its reader has not exited when the release wait runs out.
        assertEquals(listOf("ended:cancelled", "stopFallback"), d.observe { step { cancel() } })
        d.finished()

        assertEquals(emptyList<String>(), d.observe { tap(9) })
        assertEquals(RELEASED, d.state)
        assertEquals(listOf("request", "startRecorder"), d.observe { step { otherReaderExited(OtherMicrophoneReader.PHONE_FALLBACK) } })
        assertEquals(REQUESTED, d.state)
    }

    @Test
    fun an_explicit_start_while_the_phone_fallback_reader_never_exits_ends_as_microphone_owner() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        d.finished()
        d.readerExit()
        d.callback(NOT_SCO)
        d.step { fallbackVerified(InputKindVerification.VERIFIED) }
        d.step { cancel() }
        d.finished()
        d.tap(9)
        assertEquals(
            listOf(unavailable(CommandUnavailableReason.MICROPHONE_OWNER), CommandRouteEffect.RouteNotAcquired(9)),
            d.fire(CommandRouteTimer.OTHER_READER_TEARDOWN),
        )
        assertEquals(1, d.platform.requests)
    }

    @Test
    fun an_ineligible_fallback_offer_lapses_at_released() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        d.finished()
        d.readerExit()
        d.platform.mode = AudioModeRead.NOT_NORMAL
        assertEquals(listOf("settledReleased"), d.observe { callback(NOT_SCO) })
        d.platform.mode = AudioModeRead.NORMAL
        assertEquals(listOf("wakeRearm"), d.observe { finished() })
    }

    @Test
    fun cancel_withdraws_the_fallback_offer() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        assertEquals(emptyList<String>(), d.observe { step { cancel() } })
        d.finished()
        d.readerExit()
        assertEquals(listOf("settledReleased", "wakeRearm"), d.observe { callback(NOT_SCO) })
    }

    @Test
    fun loss_after_the_connect_edge_in_requested_connected_and_live_discards_and_falls_back_after_release() {
        val requested = from("idle")
        requested.tap()
        requested.callback(SCO)
        assertEquals(REQUESTED, requested.state) // connect edge seen, recorder not yet verified
        for (d in listOf(requested, from("connected"), from("live"))) {
            assertEquals(listOf(ended(CommandOutcome.DISCARDED), CommandRouteEffect.StopCommandReader(1)), d.callback(NOT_SCO))
            assertEquals(STOPPING, d.state)
            d.finished()
            assertEquals(listOf("clear"), d.observe { readerExit() })
            // The loss path does not establish Released: the release edge after the clear does.
            assertEquals(CLEARING, d.state)
            assertEquals(listOf("fallback", "settledReleased"), d.observe { callback(NOT_SCO) })
        }
    }

    @Test
    fun a_call_during_a_command_ends_unavailable_then_the_late_edge_releases() {
        val d = from("live")
        d.platform.device = SCO
        assertEquals(listOf("ended:cancelled", "stopReader"), d.observe { mode(AudioModeRead.NOT_NORMAL) })
        d.finished()
        d.readerExit()
        assertEquals(listOf("settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(emptyList<String>(), d.observe { mode(AudioModeRead.NORMAL) })
        assertEquals(listOf("settledReleased", "wakeRearm"), d.observe { callback(NOT_SCO) })
        assertEquals(RELEASED, d.state)
    }

    @Test
    fun release_deadline_expiry_blocks_automatic_starts_and_wake() {
        val d = from("clearing")
        assertEquals(listOf("settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("ended:unavailable"), d.observe { step { start(CommandStartTrigger.AUTOMATIC) } })
        d.finished()
        assertEquals(listOf("ended:unavailable"), d.observe { step { start(CommandStartTrigger.WAKE) } })
    }

    @Test
    fun late_release_edge_releases_from_unavailable() {
        val d = from("unavailable")
        assertEquals(listOf("settledReleased", "wakeRearm"), d.observe { callback(NOT_SCO) })
        assertEquals(RELEASED, d.state)
        assertEquals(WakeAdmission.ALLOWED, d.lifecycle.wakeAdmission())
    }

    @Test
    fun reader_teardown_expiry_still_clears_and_starts_no_recorder_until_the_late_exit() {
        val d = from("live")
        d.step { captureEnded(generation) }
        d.finished()
        assertEquals(listOf("clear"), d.observe { fire(CommandRouteTimer.TEARDOWN) })
        assertEquals(emptyList<String>(), d.observe { tap() })
        assertEquals(listOf("settledReleased"), d.observe { callback(NOT_SCO) })
        assertEquals(RELEASED, d.state)
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("request", "startRecorder"), d.observe { readerExit() })
        assertEquals(REQUESTED, d.state)
        assertEquals(1, d.platform.clears)
    }

    @Test
    fun a_reader_that_misses_teardown_keeps_wake_off_past_the_rearm_deadline_until_it_exits() {
        val d = from("unavailableReaderUnreleased")
        assertEquals(emptyList<String>(), d.observe { fire(CommandRouteTimer.WAKE_REARM) })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("wakeRearmVerified"), d.observe { readerExit() })
    }

    @Test
    fun unplanned_reader_exit_ends_the_command_and_clears_at_once() {
        val d = from("live")
        assertEquals(listOf("clear", "ended:reader_failed"), d.observe { readerExit() })
        assertEquals(CLEARING, d.state)
    }

    @Test
    fun events_of_an_older_generation_and_stale_timers_are_void() {
        val d = from("live")
        assertEquals(emptyList<String>(), d.observe { step { captureEnded(generation - 1) } })
        assertEquals(emptyList<String>(), d.observe { step { commandReaderExited(generation - 1) } })
        assertEquals(emptyList<String>(), d.observe { step { timerFired(CommandRouteTimer.UTTERANCE_CAP, CommandRouteDriver.VOID_TOKEN) } })
        assertEquals(LIVE, d.state)
    }

    @Test
    fun tap_in_stopping_runs_at_released_under_the_gate() {
        val d = from("stopping")
        assertEquals(emptyList<String>(), d.observe { tap() })
        assertEquals(emptyList<String>(), d.observe { tap() }) // repeats coalesce into the one queued start
        d.readerExit()
        assertEquals(listOf("request", "settledReleased", "startRecorder"), d.observe { callback(NOT_SCO) })
        assertEquals(REQUESTED, d.state)
        assertEquals(2, d.platform.requests)
    }

    @Test
    fun tap_in_clearing_ends_unavailable_at_the_release_expiry() {
        val d = from("clearing")
        d.tap()
        assertEquals(listOf("ended:unavailable", "settledUnavailable"), d.observe { fire(CommandRouteTimer.RELEASE) })
        assertEquals(1, d.platform.requests)
    }

    @Test
    fun queued_start_is_dropped_by_cancel_stop_and_permission_loss() {
        val drops = listOf<CommandRouteDriver.() -> Unit>(
            { step { cancel() } },
            { step { stop() } },
            { platform.permission = false; step { permissionLost() }; platform.permission = true },
        )
        for (drop in drops) {
            val d = from("stopping")
            d.tap()
            d.drop()
            d.readerExit()
            d.callback(NOT_SCO)
            assertEquals(RELEASED, d.state)
            assertEquals(1, d.platform.requests)
        }
    }

    /** The busy span runs from capture start through STT, execution and feedback. */
    @Test
    fun a_tap_during_the_busy_span_is_ignored_and_one_after_it_is_queued() {
        val busy = from("live")
        busy.step { captureEnded(generation) }
        assertEquals(emptyList<String>(), busy.observe { tap() })
        busy.readerExit()
        assertEquals(listOf("settledReleased"), busy.observe { callback(NOT_SCO) })
        assertEquals(1, busy.platform.requests)
        assertEquals(listOf("wakeRearm"), busy.observe { finished() })

        // The command ended unavailable at once; once it finished, a tap in Stopping is queued and
        // runs at Released ahead of the pending fallback offer.
        val queued = from("connected")
        queued.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        queued.finished()
        assertEquals(STOPPING, queued.state)
        assertEquals(emptyList<String>(), queued.observe { tap() })
        queued.readerExit()
        assertEquals(listOf("request", "settledReleased", "startRecorder"), queued.observe { callback(NOT_SCO) })
        assertEquals(REQUESTED, queued.state)
    }

    @Test
    fun a_fallback_offer_released_during_the_busy_span_starts_when_the_command_finishes() {
        val d = from("connected")
        d.fire(CommandRouteTimer.FIRST_LIVE_FRAME)
        d.readerExit()
        assertEquals(listOf("settledReleased"), d.observe { callback(NOT_SCO) })
        assertEquals(listOf("fallback"), d.observe { finished() })
    }

    @Test
    fun retry_from_unavailable_needs_a_fresh_read_that_is_not_sco() {
        val allowed = from("unavailable")
        assertEquals(listOf("request", "startRecorder"), allowed.observe { tap() })
        assertEquals(REQUESTED, allowed.state)
        val refused = from("unavailable")
        refused.platform.device = SCO
        assertEquals(listOf(unavailable(CommandUnavailableReason.IDLE_GATE_SCO)), refused.tap())
        assertEquals(UNAVAILABLE, refused.state)
        assertEquals(1, refused.platform.requests)
        val unreleased = from("unavailableReaderUnreleased")
        unreleased.platform.device = NOT_SCO
        assertEquals(listOf(unavailable(CommandUnavailableReason.MICROPHONE_OWNER)), unreleased.tap())
    }

    @Test
    fun wake_rearm_by_deadline_then_a_detection_ends_unavailable_without_a_request() {
        val d = from("unavailable")
        assertEquals(routeFixtureDeadlines().wakeRearmWithoutReleaseMs, d.scheduled.getValue(CommandRouteTimer.WAKE_REARM).first)
        assertEquals(listOf("wakeRearmVerified"), d.observe { fire(CommandRouteTimer.WAKE_REARM) })
        assertEquals(WakeAdmission.VERIFIED_BUILT_IN_ONLY, d.lifecycle.wakeAdmission())
        assertEquals(emptyList<String>(), d.observe { wakeListening(InputKindVerification.VERIFIED) })
        assertEquals(listOf(unavailable(CommandUnavailableReason.ROUTE_NOT_RELEASED)), d.step { wakeDetected() })
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(1, d.platform.requests)
    }

    /**
     * A wake-triggered command start while the route is Unavailable ends as an
     * unavailable command and requests no route; the wake re-arm offered afterwards does not leave Unavailable.
     */
    @Test
    fun a_tagged_wake_start_while_unavailable_ends_unavailable_requests_nothing_and_keeps_the_route_unavailable() {
        val d = from("unavailableWakeRearmed")
        val started = d.step { start(CommandStartTrigger.WAKE, 9) }
        assertTrue(started.contains(unavailable(CommandUnavailableReason.ROUTE_NOT_RELEASED)))
        assertTrue(started.contains(CommandRouteEffect.RouteNotAcquired(9)))
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(1, d.platform.requests)
        d.wakeExit()
        assertEquals(listOf("wakeRearmVerified"), d.observe { finished() })
        assertEquals(UNAVAILABLE, d.state)
        assertEquals(1, d.platform.requests)
    }

    @Test
    fun wake_rearm_by_deadline_refuses_a_recorder_not_verified_as_built_in() {
        for (verification in listOf(InputKindVerification.UNVERIFIABLE, InputKindVerification.MISMATCH)) {
            val d = from("unavailable")
            d.fire(CommandRouteTimer.WAKE_REARM)
            assertEquals(verification.name, listOf("stopWake"), d.observe { wakeListening(verification) })
        }
    }

    @Test
    fun foreign_sco_holder_refuses_starts_and_keeps_the_route_unavailable_until_it_ends() {
        val idle = from("idle")
        idle.callback(SCO)
        assertEquals(listOf("ended:unavailable"), idle.observe { tap() })
        val wake = from("idle")
        assertEquals(listOf("stopWake"), wake.observe { wakeListening(InputKindVerification.MISMATCH) })
        val clearing = from("clearing")
        clearing.callback(SCO)
        clearing.fire(CommandRouteTimer.RELEASE)
        assertEquals(UNAVAILABLE, clearing.state)
        assertEquals(listOf("settledReleased", "wakeRearm"), clearing.observe { callback(NOT_SCO) })
    }

    @Test
    fun a_call_already_active_opens_no_recorder() {
        val d = from("idle")
        d.platform.mode = AudioModeRead.NOT_NORMAL
        assertEquals(listOf(unavailable(CommandUnavailableReason.AUDIO_MODE)), d.tap())
        assertEquals(0, d.platform.requests)
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
    }

    @Test
    fun mode_recovery_starts_only_a_fresh_wake_and_own_callbacks_cannot_clear_suspension() {
        val d = from("idleWakeListening")
        assertEquals(listOf("stopWake"), d.observe { mode(AudioModeRead.NOT_NORMAL) })
        d.wakeExit()
        d.platform.mode = AudioModeRead.NORMAL
        assertEquals(emptyList<String>(), d.observe { callback(SCO) })
        assertEquals(emptyList<String>(), d.observe { callback(NOT_SCO) })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("wakeRearm"), d.observe { step { audioModeChanged() } })
    }

    /**
     * Foreign holder: another app holds SCO while wake
     * listens. Wake pauses (it never listens on the headset), and the clear edge re-arms it once on a verified
     * built-in recorder, with no timer and no Retry.
     */
    @Test
    fun a_foreign_sco_hold_pauses_wake_and_its_clear_edge_rearms_it_once_on_a_verified_built_in_recorder() {
        val d = from("idleWakeListening")
        assertEquals(listOf("foreignHeld", "stopWake"), d.observe { callback(SCO) })
        assertEquals(CommandRouteEffect.ForeignHolderChanged(held = true, wakeStopped = true), d.effects.last { it is CommandRouteEffect.ForeignHolderChanged })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        // The reader's exit and a repeated callback of the same hold offer nothing.
        assertEquals(emptyList<String>(), d.observe { wakeExit() })
        assertEquals(emptyList<String>(), d.observe { callback(SCO) })
        assertEquals(emptyList<String>(), d.observe { finished() })
        assertEquals(listOf("foreignCleared", "wakeRearmVerified"), d.observe { callback(NOT_SCO) })
        assertEquals(WakeAdmission.VERIFIED_BUILT_IN_ONLY, d.lifecycle.wakeAdmission())
        assertEquals(emptyList<String>(), d.observe { wakeListening(InputKindVerification.VERIFIED) })
        assertEquals(WakeAdmission.ALLOWED, d.lifecycle.wakeAdmission())
        // The same clear edge twice offers nothing more.
        assertEquals(emptyList<String>(), d.observe { callback(NOT_SCO) })
        assertEquals(0, d.platform.requests)
    }

    @Test
    fun a_foreign_hold_while_wake_is_not_listening_still_waits_for_the_clear_edge() {
        val d = from("released")
        assertEquals(listOf("foreignHeld"), d.observe { callback(SCO) })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("foreignCleared", "wakeRearmVerified"), d.observe { callback(NOT_SCO) })
    }

    @Test
    fun the_wake_recorder_that_re_arms_after_a_foreign_hold_must_be_verified_as_built_in() {
        for (verification in listOf(InputKindVerification.MISMATCH, InputKindVerification.UNVERIFIABLE)) {
            val d = from("idleWakeListening")
            d.callback(SCO)
            d.wakeExit()
            d.callback(NOT_SCO)
            assertEquals(verification.name, listOf("stopWake"), d.observe { wakeListening(verification) })
            d.wakeExit()
            assertEquals(WakeAdmission.VERIFIED_BUILT_IN_ONLY, d.lifecycle.wakeAdmission())
        }
    }

    @Test
    fun an_sco_read_during_a_call_is_the_suspensions_and_no_foreign_hold() {
        val d = from("idleWakeListening")
        assertEquals(listOf("stopWake"), d.observe { mode(AudioModeRead.NOT_NORMAL) })
        assertEquals(emptyList<String>(), d.observe { callback(SCO) })
        d.wakeExit()
        // Back in normal mode with the headset still held, the fresh read is a foreign hold.
        d.platform.mode = AudioModeRead.NORMAL
        assertEquals(listOf("foreignHeld"), d.observe { step { audioModeChanged() } })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(listOf("foreignCleared", "wakeRearmVerified"), d.observe { callback(NOT_SCO) })
    }

    @Test
    fun a_foreign_holder_gone_before_its_callback_does_not_strand_the_next_acquisition_or_wake() {
        val d = from("idle")
        d.callback(SCO)
        d.platform.device = NOT_SCO
        assertEquals(listOf("foreignCleared", "request", "startRecorder"), d.observe { tap() })
        d.verified()
        d.callback(SCO)
        d.step { liveFrame(d.lifecycle.generation) }
        d.step { captureEnded(d.lifecycle.generation) }
        d.readerExit()
        d.callback(NOT_SCO)
        d.finished()
        assertEquals(RELEASED, d.state)
        assertEquals(WakeAdmission.ALLOWED, d.lifecycle.wakeAdmission())
    }

    @Test
    fun silencing_without_a_mode_change_requires_an_explicit_retry() {
        val d = from("idle")
        d.step { captureSilenced() }
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(emptyList<String>(), d.observe { mode(AudioModeRead.NORMAL) })
        assertEquals(listOf(unavailable(CommandUnavailableReason.SILENCED)), d.step { start(CommandStartTrigger.AUTOMATIC) })
        d.finished()
        assertEquals(listOf("request", "startRecorder"), d.observe { tap() })
    }

    @Test
    fun stop_while_suspended_prevents_a_later_rearm() {
        val d = from("idleWakeListening")
        d.mode(AudioModeRead.NOT_NORMAL)
        d.wakeExit()
        d.step { stop() }
        assertEquals(emptyList<String>(), d.observe { mode(AudioModeRead.NORMAL) })
    }

    @Test
    fun stop_during_a_command_keeps_the_lease_until_released_without_a_rearm() {
        val d = from("live")
        assertEquals(listOf("ended:cancelled", "stopReader"), d.observe { step { stop() } })
        d.finished()
        d.readerExit()
        assertEquals(listOf("settledReleased"), d.observe { callback(NOT_SCO) })
    }

    /** One attempt per eligibility event and no retry of an unknown snapshot (the manifest's caps). */
    @Test
    fun unknown_state_and_refused_requests_never_count_as_success_and_are_not_retried() {
        val unknownMode = from("idle")
        unknownMode.platform.mode = AudioModeRead.UNKNOWN
        assertEquals(listOf(unavailable(CommandUnavailableReason.UNKNOWN_STATE)), unknownMode.tap())
        val unknownRoute = from("idle")
        unknownRoute.platform.device = CommunicationDeviceRead.UNKNOWN
        assertEquals(listOf(unavailable(CommandUnavailableReason.UNKNOWN_STATE)), unknownRoute.tap())
        val rejected = from("idle")
        rejected.platform.requestAccepted = false
        assertEquals(listOf(unavailable(CommandUnavailableReason.REQUEST_REJECTED)), rejected.tap())
        // A permission the platform refuses at the call (e.g. MODIFY_AUDIO_SETTINGS) is a refused request.
        val denied = from("idle")
        denied.platform.requestFailure = SecurityException("denied")
        assertEquals(listOf(unavailable(CommandUnavailableReason.REQUEST_REJECTED)), denied.tap())
        for (d in listOf(unknownMode, unknownRoute, rejected, denied)) {
            assertEquals(IDLE, d.state)
            assertEquals(0, d.platform.requests)
            assertEquals(0, d.platform.clears)
            // The controller's span ends; nothing was retried behind it.
            assertTrue(d.observe { finished() }.none { it == "request" })
        }
        val noPermission = from("idle")
        noPermission.platform.permission = false
        assertEquals(listOf(unavailable(CommandUnavailableReason.PERMISSION)), noPermission.tap())
    }

    @Test
    fun an_unverifiable_recorder_never_reaches_connected_and_a_mismatch_fails() {
        val unverifiable = from("idle")
        unverifiable.tap()
        unverifiable.verified(InputKindVerification.UNVERIFIABLE)
        unverifiable.callback(SCO)
        assertEquals(REQUESTED, unverifiable.state)
        assertEquals(listOf("ended:unavailable", "stopReader"), unverifiable.observe { fire(CommandRouteTimer.ACTIVATION) })
        val mismatch = from("idle")
        mismatch.tap()
        assertEquals(listOf("ended:reader_failed", "stopReader"), mismatch.observe { verified(InputKindVerification.MISMATCH) })
    }

    @Test
    fun without_a_unique_current_pair_the_command_uses_the_built_in_path() {
        val d = from("idle")
        d.platform.pair = null
        assertEquals(listOf("builtInPath"), d.observe { tap() })
    }

    @Test
    fun a_wake_started_command_waits_for_the_wake_reader_then_passes_the_gate() {
        val d = from("idleWakeListening")
        assertEquals(listOf("stopWake"), d.observe { step { wakeDetected() } })
        assertEquals(listOf("request", "startRecorder"), d.observe { wakeExit() })
        assertEquals(REQUESTED, d.state)
    }

    @Test
    fun wake_off_lets_an_active_command_finish() {
        val d = from("live")
        assertEquals(emptyList<String>(), d.observe { step { setWakeEnabled(false) } })
        assertEquals(LIVE, d.state)
        assertEquals(listOf("ended:captured", "stopReader"), d.observe { step { captureEnded(generation) } })
    }

    /**
     * Wake re-arm after a command whose busy span ended with no wake intent (an activity-only tap after
     * Stop, a tap with wake off: CommandPcmChannel sends setWakeEnabled(false), then commandFinished). Dart's next
     * wake start is refused at the gate; that refusal says wake is wanted, so the next admission edge offers it.
     * Without this, the clear edge of a foreign hold offers nothing.
     */
    @Test
    fun a_refused_wake_start_after_a_command_without_wake_intent_is_offered_at_the_foreign_clear_edge() {
        val d = from("idle")
        d.live(); d.step { captureEnded(d.lifecycle.generation) }; d.readerExit(); d.callback(NOT_SCO)
        d.step { setWakeEnabled(false) }; d.finished()
        assertEquals(RELEASED, d.state)
        assertEquals(listOf("foreignHeld"), d.observe { callback(SCO) })
        assertEquals(WakeAdmission.DENIED, d.lifecycle.wakeAdmission())
        assertEquals(emptyList<String>(), d.observe { step { wakeStartRefused() } })
        assertEquals(listOf("foreignCleared", "wakeRearmVerified"), d.observe { callback(NOT_SCO) })
    }

    @Test
    fun a_wake_start_refused_while_clearing_after_a_command_without_wake_intent_is_offered_at_released() {
        val d = from("idle")
        d.live(); d.step { captureEnded(d.lifecycle.generation) }
        d.step { setWakeEnabled(false) }; d.finished()
        d.readerExit()
        assertEquals(CLEARING, d.state)
        assertEquals(emptyList<String>(), d.observe { step { wakeStartRefused() } })
        assertEquals(listOf("settledReleased", "wakeRearm"), d.observe { callback(NOT_SCO) })
    }

    @Test
    fun without_a_refused_start_a_command_without_wake_intent_still_offers_no_wake() {
        val d = from("idle")
        d.live(); d.step { captureEnded(d.lifecycle.generation) }
        d.step { setWakeEnabled(false) }; d.finished()
        d.readerExit()
        assertEquals(listOf("settledReleased"), d.observe { callback(NOT_SCO) })
    }
}
