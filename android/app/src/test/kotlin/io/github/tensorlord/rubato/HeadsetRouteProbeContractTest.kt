package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class HeadsetRouteProbeContractTest {
    // ---- configuration ----

    @Test
    fun named_fixture_accepts_its_configured_trials_and_bounds() {
        val config = HeadsetRouteProbeConfig.fromMap(namedFixtureInput())

        assertEquals(NAMED_FIXTURE_TRIAL_COUNT, config.trials.size)
        assertEquals(NAMED_FIXTURE_MAX_FRAMES_PER_TRIAL, config.maxFramesPerTrial)
        assertTrue(config.trials.any { it.scenario == "delayedConsumption" })
    }

    /**
     * The trials above are built in code; the probe tool sends the tracked file to the phone. Both
     * must describe the same run apart from the address, so a change to either alone fails here.
     */
    @Test
    fun the_in_code_named_fixture_is_the_tracked_probe_fixture_file() {
        val file = java.io.File(System.getProperty("user.dir"), "../../tool/fixtures/headset_route_probe.json")
        assertTrue("fixture file ${file.path} is missing", file.isFile)
        val fromFile = plainValue(org.json.JSONObject(file.readText().removePrefix("﻿")))

        // The microphone address depends on the phone; the fake platform has another than the file.
        val fileConfig = HeadsetRouteProbeConfig.fromMap(fromFile)
        assertEquals(
            HeadsetRouteProbeConfig.fromMap(namedFixtureInput()),
            fileConfig.copy(builtInMicrophoneAddress = FakeProbePlatform.PRIMARY_ADDRESS),
        )
    }

    @Test
    fun valid_trial_fields_are_parsed() {
        val config = HeadsetRouteProbeConfig.fromMap(
            configMap(
                trialMap("cold"),
                trialMap("offset", start = "afterClearOffset", offset = 250),
                trialMap("wake", route = "builtIn", start = "afterClearOffset", offset = 0),
                trialMap("forced", extra = mapOf("forcedActivationDeadlineMs" to 150)),
                trialMap("windowed", start = "observationWindowEnd"),
            ),
        )
        assertEquals(2000L, config.postClearObservationMs)
        assertEquals(
            listOf("bluetoothSco", "bluetoothSco", "builtIn", "bluetoothSco", "bluetoothSco"),
            config.trials.map { it.requestedRoute },
        )
        assertEquals("observationWindowEnd", config.trials[4].startCondition)
        assertNull(config.trials[4].startOffsetMs)
        assertEquals(250L, config.trials[1].startOffsetMs)
        assertEquals("releaseEdge", config.trials[0].startCondition)
        assertNull(config.trials[0].startOffsetMs)
        assertEquals(150L, config.trials[3].forcedActivationDeadlineMs)
    }

    @Test
    fun every_start_offset_and_forced_deadline_of_the_fixed_sets_is_accepted() {
        for (offset in listOf(0, 100, 250, 500)) {
            HeadsetRouteProbeConfig.fromMap(configMap(trialMap("t", start = "afterClearOffset", offset = offset)))
        }
        for (deadline in listOf(50, 150, 300)) {
            HeadsetRouteProbeConfig.fromMap(
                configMap(trialMap("t", extra = mapOf("forcedActivationDeadlineMs" to deadline))),
            )
        }
    }

    @Test
    fun invalid_configurations_are_rejected_before_audio_access() {
        val cases: Map<String, Map<String, Any?>> = mapOf(
            "version 1" to configMap(trialMap("t")) + ("version" to 1),
            "unknown schema" to configMap(trialMap("t")) + ("schema" to "voice-audio-routing-fixtures-v0"),
            "no observation window" to configMap(trialMap("t")) - "postClearObservationMs",
            "zero observation window" to configMap(trialMap("t")) + ("postClearObservationMs" to 0),
            "observation window above bound" to configMap(trialMap("t")) + ("postClearObservationMs" to 10_001),
            "no route" to configMap(trialMap("t") - "requestedRoute"),
            "wired route" to configMap(trialMap("t", route = "wired")),
            "no start condition" to configMap(trialMap("t") - "startCondition"),
            "unknown start condition" to configMap(trialMap("t", start = "immediately")),
            "offset outside the set" to configMap(trialMap("t", start = "afterClearOffset", offset = 200)),
            "offset missing" to configMap(trialMap("t", start = "afterClearOffset")),
            "offset with release edge" to configMap(trialMap("t", offset = 100)),
            "offset with observation window end" to configMap(
                trialMap("t", start = "observationWindowEnd", offset = 100),
            ),
            "forced deadline outside the set" to configMap(
                trialMap("t", extra = mapOf("forcedActivationDeadlineMs" to 100)),
            ),
            "forced expiry on built-in" to configMap(
                trialMap("t", route = "builtIn", extra = mapOf("forcedActivationDeadlineMs" to 50)),
            ),
            "forced expiry with hold" to configMap(
                trialMap("t", extra = mapOf("forcedActivationDeadlineMs" to 50, "holdMs" to 1000)),
            ),
            "no delayed consumption" to configMap(trialMap("t") - "delayedConsumptionMs"),
            "duplicate ids" to configMap(trialMap("t"), trialMap("t")),
            "frame cap above bound" to configMap(trialMap("t")) + ("maxFramesPerTrial" to 9),
            "built-in trial without a microphone address" to
                configMap(trialMap("t", route = "builtIn")) - "builtInMicrophoneAddress",
            "blank microphone address" to configMap(trialMap("t")) + ("builtInMicrophoneAddress" to " "),
            "microphone address of the wrong type" to configMap(trialMap("t")) + ("builtInMicrophoneAddress" to 15),
            "microphone address above bound" to
                configMap(trialMap("t")) + ("builtInMicrophoneAddress" to "x".repeat(65)),
        )
        for ((name, input) in cases) {
            assertThrows(name, IllegalArgumentException::class.java) {
                HeadsetRouteProbeConfig.fromMap(input)
            }
        }
    }

    @Test
    fun a_run_holds_up_to_sixty_four_trials() {
        val trials = (1..64).map { trialMap("t$it") }
        assertEquals(64, HeadsetRouteProbeConfig.fromMap(configMap(*trials.toTypedArray())).trials.size)
        assertThrows(IllegalArgumentException::class.java) {
            HeadsetRouteProbeConfig.fromMap(configMap(*(trials + trialMap("t65")).toTypedArray()))
        }
    }

    @Test
    fun hold_duration_is_optional_and_bounded() {
        assertTrue(HeadsetRouteProbeConfig.fromMap(configMap(trialMap("t"))).trials.all { it.holdMs == null })
        for (valid in listOf(1, 60000)) {
            val config = HeadsetRouteProbeConfig.fromMap(configMap(trialMap("t", extra = mapOf("holdMs" to valid))))
            assertEquals(valid.toLong(), config.trials.single().holdMs)
        }
        for (invalid in listOf(0, 60001, 1.5, "100")) {
            assertThrows(IllegalArgumentException::class.java) {
                HeadsetRouteProbeConfig.fromMap(configMap(trialMap("t", extra = mapOf("holdMs" to invalid))))
            }
        }
    }

    // ---- trial behaviour on the platform seam ----

    @Test
    fun built_in_trial_makes_no_communication_device_call() {
        val platform = FakeProbePlatform()
        val trial = runProbe(platform, trialMap("wake", route = "builtIn")).single()

        assertTrue(platform.calls.isEmpty())
        assertEquals(platform.builtInMic, platform.recorders.single().preferred)
        assertEquals("builtIn", trial["requestedRoute"])
        assertEquals("recorderStart", (trial["origin"] as Map<*, *>)["event"])
        assertEquals("notRequired", (trial["request"] as Map<*, *>)["status"])
        assertEquals("notRequired", (trial["routeRelease"] as Map<*, *>)["status"])
        assertEquals("notCleared", (trial["postClear"] as Map<*, *>)["status"])
        assertEquals(0L, eventOffset(trial, "recorderStart"))
        assertEquals(15, event(trial, "recorderRoutedDevice")["deviceType"])
        assertEquals(1, event(trial, "communicationDeviceRead")["readDeviceType"])
    }

    @Test
    fun sco_only_run_needs_no_microphone_address() {
        val config = HeadsetRouteProbeConfig.fromMap(configMap(trialMap("t")) - "builtInMicrophoneAddress")
        assertNull(config.builtInMicrophoneAddress)
    }

    @Test
    fun built_in_trial_records_from_the_microphone_the_fixture_names_among_several() {
        val platform = FakeProbePlatform()
        val config = configMap(trialMap("wake", route = "builtIn")) + ("builtInMicrophoneAddress" to "back")
        val trial = (HeadsetRouteProbeRunner(platform, HeadsetRouteProbeConfig.fromMap(config)).run()["trials"] as List<*>)
            .single() as Map<*, *>

        assertEquals("completed", trial["status"])
        assertEquals(platform.backMic, platform.recorders.single().preferred)
    }

    @Test
    fun built_in_trial_fails_unless_exactly_one_input_has_the_named_address() {
        for ((address, count) in listOf("front" to 0, FakeProbePlatform.DUPLICATE_ADDRESS to 2)) {
            val platform = FakeProbePlatform()
            val config = configMap(trialMap("wake", route = "builtIn")) + ("builtInMicrophoneAddress" to address)
            val trial = (HeadsetRouteProbeRunner(platform, HeadsetRouteProbeConfig.fromMap(config)).run()["trials"] as List<*>)
                .single() as Map<*, *>

            assertEquals("failed", trial["status"])
            assertEquals("builtInInputCount:$count", trial["reason"])
            assertTrue(platform.recorders.isEmpty())
        }
    }

    @Test
    fun sco_trial_reports_every_offset_from_the_request_call() {
        val platform = FakeProbePlatform(connectDelayMs = 120, releaseDelayMs = 60)
        val result = runProbeResult(platform, trialMap("cold"))
        val trial = (result["trials"] as List<*>).single() as Map<*, *>

        assertEquals(listOf("findCommunicationSink", "setCommunicationDevice", "clearCommunicationDevice"), platform.calls)
        val origin = trial["origin"] as Map<*, *>
        assertEquals("request", origin["event"])
        assertEquals(FakeProbePlatform.START_MS, origin["elapsedRealtimeMs"])
        assertEquals(FakeProbePlatform.WALL_OFFSET_MS + FakeProbePlatform.START_MS, origin["wallClockMs"])
        assertEquals(FakeProbePlatform.LOCAL_TIME, origin["localTime"])
        assertEquals(0L, eventOffset(trial, "requestRead"))
        assertEquals(1, event(trial, "requestRead")["readDeviceType"])
        assertEquals(0L, eventOffset(trial, "request"))
        assertEquals(0L, eventOffset(trial, "recorderStart"))
        // Eight 32 ms reads; the link connects at 120 ms, released 60 ms after the clear.
        assertEquals(120L, eventOffset(trial, "connectEdge"))
        assertEquals(256L, eventOffset(trial, "stopRequest"))
        assertEquals(256L, eventOffset(trial, "clear"))
        assertEquals(316L, eventOffset(trial, "releaseEdge"))
        val edges = trial["edges"] as Map<*, *>
        assertEquals(false, edges["requestReadSco"])
        assertEquals(120L, edges["connectEdgeMs"])
        assertEquals(256L, edges["clearMs"])
        assertEquals(316L, edges["releaseEdgeMs"])
        assertNull(edges["lossEdgeMs"])
        val silencing = trial["silencing"] as Map<*, *>
        val crossings = silencing["firstCrossingMs"] as Map<*, *>
        for (threshold in listOf("1", "2", "4", "8", "16", "32")) assertEquals(128L, crossings[threshold])
        for (threshold in listOf("64", "128", "256", "512", "1024")) assertNull(crossings[threshold])
        assertEquals(128L, silencing["firstNonSilentMs"])
        assertEquals(FakeProbePlatform.LIVE_SAMPLE.toInt(), silencing["maxAbsSample"])
        assertEquals("request", silencing["offsetOrigin"])
        val postClear = trial["postClear"] as Map<*, *>
        assertEquals("releaseEdge", postClear["status"])
        assertEquals(60L, postClear["releaseEdgeAfterClearMs"])
        assertEquals(2256L, postClear["windowEndMs"])
        // The run returns only after the last observation window has closed.
        assertTrue(platform.now >= FakeProbePlatform.START_MS + 2256)
        assertTrue(HeadsetRouteProbeResultContract.isSafe(result))
        assertEquals(10274, result["appUid"])
    }

    @Test
    fun start_after_clear_offset_waits_from_the_previous_clear() {
        val platform = FakeProbePlatform()
        val trials = runProbe(
            platform,
            trialMap("first"),
            trialMap("second", start = "afterClearOffset", offset = 250),
        )
        val start = trials[1]["start"] as Map<*, *>
        assertEquals("offsetElapsed", start["status"])
        assertEquals("first", start["previousClearTrialId"])
        assertEquals(-250L, start["previousClearOffsetMs"])
        // The first trial's window is still open when the second request is made.
        assertEquals(256L + 250L, eventOffset(trials[0], "nextTrialOrigin"))
    }

    @Test
    fun no_edge_is_attributed_after_the_next_trial_origin() {
        val platform = FakeProbePlatform(releaseDelayMs = 60)
        val trials = runProbe(
            platform,
            trialMap("first"),
            trialMap("second", start = "afterClearOffset", offset = 0),
        )
        val postClear = trials[0]["postClear"] as Map<*, *>
        assertEquals(0L, postClear["nextTrialOriginAfterClearMs"])
        assertEquals("noEdge", postClear["status"])
        assertNull((trials[0]["edges"] as Map<*, *>)["releaseEdgeMs"])
        // The platform change is still logged in the first trial's window.
        assertTrue(events(trials[0]).any { it["event"] == "communicationDeviceChanged" && it["offsetMs"] == 316L })
    }

    @Test
    fun release_edge_start_waits_for_the_edge() {
        val platform = FakeProbePlatform(releaseDelayMs = 60)
        val trials = runProbe(platform, trialMap("first"), trialMap("second"))
        val start = trials[1]["start"] as Map<*, *>
        assertEquals("releaseEdge", start["status"])
        val offset = start["previousClearOffsetMs"] as Long
        assertTrue("$offset", offset <= -60 && offset > -60 - HeadsetRouteProbeSchema.WAIT_POLL_MS)
        assertEquals(false, (trials[1]["edges"] as Map<*, *>)["requestReadSco"])
    }

    @Test
    fun observation_window_end_start_leaves_the_previous_window_whole() {
        // The link drops 1800 ms after the clear: only a start after the window sees it as the release edge.
        val platform = FakeProbePlatform(releaseDelayMs = 1800)
        val trials = runProbe(platform, trialMap("first"), trialMap("second", start = "observationWindowEnd"))
        val start = trials[1]["start"] as Map<*, *>
        assertEquals("windowEnded", start["status"])
        assertEquals("observationWindowEnd", start["condition"])
        val postClear = trials[0]["postClear"] as Map<*, *>
        assertEquals("releaseEdge", postClear["status"])
        assertEquals(1800L, postClear["releaseEdgeAfterClearMs"])
        assertTrue((postClear["nextTrialOriginAfterClearMs"] as Long) >= 2000L)
        assertEquals("completed", trials[1]["status"])
    }

    @Test
    fun release_edge_wait_is_bounded_and_records_no_edge() {
        val platform = FakeProbePlatform(releaseDelayMs = null)
        val trials = runProbe(platform, trialMap("first"), trialMap("second"))
        val start = trials[1]["start"] as Map<*, *>
        assertEquals("noEdge", start["status"])
        assertEquals(2000L, start["waitedMs"])
        assertEquals(-2000L, start["previousClearOffsetMs"])
        assertEquals("noEdge", (trials[0]["postClear"] as Map<*, *>)["status"])
        // The trial goes on: a stale start, so no connect edge can be claimed.
        assertEquals("completed", trials[1]["status"])
        assertEquals(true, (trials[1]["edges"] as Map<*, *>)["requestReadSco"])
        assertNull((trials[1]["edges"] as Map<*, *>)["connectEdgeMs"])
    }

    @Test
    fun forced_expiry_stops_the_reader_then_clears_before_connect() {
        val platform = FakeProbePlatform(connectDelayMs = 400, releaseDelayMs = 60)
        val trial = runProbe(platform, trialMap("forced", extra = mapOf("forcedActivationDeadlineMs" to 150))).single()

        val forced = trial["forcedExpiry"] as Map<*, *>
        assertEquals("expiredBeforeConnect", forced["status"])
        assertEquals(150L, forced["deadlineMs"])
        assertEquals(160L, forced["stopRequestMs"])
        assertEquals(false, forced["connectEdgeBeforeStop"])
        assertTrue(eventOffset(trial, "stopRequest")!! <= eventOffset(trial, "clear")!!)
        assertEquals(listOf("findCommunicationSink", "setCommunicationDevice", "clearCommunicationDevice"), platform.calls)
        val postClear = trial["postClear"] as Map<*, *>
        assertEquals("noEdge", postClear["status"])
        assertNull(postClear["lastCallbackAfterClearMs"])
        assertNull(postClear["lateConnectAfterClearMs"])
        assertEquals(false, postClear["dropAfterLateConnect"])
    }

    @Test
    fun forced_expiry_reports_a_late_connect_and_its_drop() {
        val platform = FakeProbePlatform(connectDelayMs = 400, releaseDelayMs = 60, lateConnectAfterClear = true)
        val trial = runProbe(platform, trialMap("forced", extra = mapOf("forcedActivationDeadlineMs" to 150))).single()

        val postClear = trial["postClear"] as Map<*, *>
        assertEquals(240L, postClear["lateConnectAfterClearMs"])
        assertEquals("releaseEdge", postClear["status"])
        assertEquals(300L, postClear["releaseEdgeAfterClearMs"])
        assertEquals(true, postClear["dropAfterLateConnect"])
        assertEquals(300L, postClear["lastCallbackAfterClearMs"])
        assertNull((trial["edges"] as Map<*, *>)["connectEdgeMs"])
    }

    @Test
    fun non_normal_mode_suspends_the_trial_before_any_request_or_recorder() {
        val platform = FakeProbePlatform().apply { mode = 2 }
        val trial = runProbe(platform, trialMap("call")).single()
        assertEquals("suspended", trial["status"])
        assertTrue(platform.calls.isEmpty())
        assertTrue(platform.recorders.isEmpty())
    }

    @Test
    fun result_contract_requires_every_trial_field() {
        val result = runProbeResult(FakeProbePlatform(), trialMap("cold"))
        assertTrue(HeadsetRouteProbeResultContract.isSafe(result))
        assertEquals("voice-audio-routing-probe-result-v3", result["schema"])
        assertEquals(3, result["version"])
        assertEquals(2L, result["fixtureVersion"])
        val trial = (result["trials"] as List<*>).single() as Map<*, *>
        for (field in listOf("requestedRoute", "start", "origin", "eventLog", "edges", "postClear", "forcedExpiry")) {
            val stripped = result + ("trials" to listOf(trial - field))
            assertFalse(field, HeadsetRouteProbeResultContract.isSafe(stripped))
        }
    }

    // ---- evidence building blocks ----

    @Test
    fun event_log_derives_edges_from_reads_after_the_request() {
        val log = HeadsetRouteEventLog(1000, 50000, "11-12 10:00:00:000", "request", routeRequested = true)
        val earpiece = HeadsetRouteRead(HeadsetRouteDevice(1, 3))
        val sco = HeadsetRouteRead(HeadsetRouteDevice(7, 9))
        log.recordRequestRead(999, earpiece)
        log.recordRequest(1000, 7)
        log.recordCommunicationRead("communicationDeviceChanged", 1300, null, sco, true)
        log.recordClear(1500, 2000)
        log.recordCommunicationRead("clearRead", 1501, null, sco, false)
        log.recordCommunicationRead("communicationDeviceChanged", 1560, null, earpiece, true)

        val edges = log.edgesSnapshot()
        assertEquals(300L, edges["connectEdgeMs"])
        assertEquals(560L, edges["releaseEdgeMs"])
        assertEquals(-1L, ((log.eventsSnapshot()["events"] as List<*>).first() as Map<*, *>)["offsetMs"])
        assertTrue(log.isOpenAt(3500))
        assertFalse(log.isOpenAt(3501))
    }

    @Test
    fun event_log_claims_no_connect_edge_after_a_stale_or_failed_request_read() {
        for (requestRead in listOf(HeadsetRouteRead(HeadsetRouteDevice(7, 9)), HeadsetRouteRead(null, failed = true))) {
            val log = HeadsetRouteEventLog(1000, 50000, "t", "request", routeRequested = true)
            log.recordRequestRead(1000, requestRead)
            log.recordRequest(1000, 7)
            log.recordCommunicationRead("communicationDeviceChanged", 1300, null, HeadsetRouteRead(HeadsetRouteDevice(7, 9)), true)
            assertNull(log.edgesSnapshot()["connectEdgeMs"])
        }
    }

    @Test
    fun event_log_reports_no_release_edge_without_an_sco_read() {
        val log = HeadsetRouteEventLog(1000, 50000, "t", "request", routeRequested = true)
        val earpiece = HeadsetRouteRead(HeadsetRouteDevice(1, 3))
        log.recordRequestRead(1000, earpiece)
        log.recordRequest(1000, 7)
        log.recordClear(1100, 2000)
        log.recordCommunicationRead("communicationDeviceChanged", 1150, null, earpiece, true)
        assertNull(log.edgesSnapshot()["releaseEdgeMs"])
        assertEquals("noEdge", log.postClearSnapshot()["status"])
        assertEquals(50L, log.postClearSnapshot()["lastCallbackAfterClearMs"])
    }

    @Test
    fun hold_evidence_reports_observed_silence_and_first_signal() {
        val evidence = HeadsetRouteHoldEvidence()
        evidence.record(40, false)
        evidence.record(70, false)
        evidence.record(100, true)
        evidence.record(130, false)
        evidence.record(160, true)
        val result = evidence.result(1000, 1000)
        assertEquals(100L, result["firstNonSilentMs"])
        assertEquals(90L, result["observedSilentIntervalMs"])
        assertEquals(5, result["observedFrames"])
        assertEquals(null, HeadsetRouteHoldEvidence().result(1000, 1000)["firstNonSilentMs"])
    }

    @Test
    fun communication_route_lease_requests_and_releases_only_owned_sink() {
        var requestCount = 0
        var releaseCount = 0
        val api = object : HeadsetRouteCommunicationApi {
            override val supported = true
            override fun setCommunicationDevice(device: HeadsetRouteCommunicationDevice): Boolean {
                requestCount++
                return true
            }

            override fun clearCommunicationDevice() {
                releaseCount++
            }
        }
        val lease = HeadsetRouteCommunicationLease(api)

        assertEquals("accepted", lease.request(HeadsetRouteCommunicationDevice(TYPE_BLUETOOTH_SCO))["status"])
        assertEquals("released", lease.release()["status"])
        assertEquals("notRequired", lease.release()["status"])
        assertEquals(1, requestCount)
        assertEquals(1, releaseCount)
    }

    @Test
    fun rejected_route_request_does_not_clear_another_owner() {
        var releaseCount = 0
        val api = object : HeadsetRouteCommunicationApi {
            override val supported = true
            override fun setCommunicationDevice(device: HeadsetRouteCommunicationDevice) = false
            override fun clearCommunicationDevice() {
                releaseCount++
            }
        }
        val lease = HeadsetRouteCommunicationLease(api)

        assertEquals("rejected", lease.request(HeadsetRouteCommunicationDevice(TYPE_BLUETOOTH_SCO))["status"])
        assertEquals("notRequired", lease.release()["status"])
        assertEquals(0, releaseCount)
    }

    @Test
    fun non_normal_mode_blocks_recorder_creation_and_read_at_the_seam() {
        var recorderCreations = 0
        var recorderReads = 0
        val admission = HeadsetRouteProbeRecorderAdmission<Any> {
            MODE_IN_COMMUNICATION
        }

        assertTrue(HeadsetRouteProbeEligibility.isNormalMode(MODE_NORMAL))
        assertFalse(HeadsetRouteProbeEligibility.isNormalMode(MODE_IN_COMMUNICATION))
        assertTrue(listOf(MODE_IN_COMMUNICATION, INVALID_MODE).all { !HeadsetRouteProbeEligibility.isNormalMode(it) })
        assertEquals(
            null,
            admission.open {
                recorderCreations++
                Any()
            },
        )
        assertTrue(admission.read { recorderReads++ } == null)
        assertEquals(0, recorderCreations)
        assertEquals(0, recorderReads)
    }

    @Test
    fun read_counter_accounts_for_full_partial_empty_and_error_reads() {
        // 8-byte buffers hold four little-endian 16-bit samples: full is 0, 1, 0, -1; partial starts 0, -32768.
        val full = byteArrayOf(0, 0, 1, 0, 0, 0, -1, -1)
        val partial = byteArrayOf(0, 0, 0, -128, 7, 0, 9, 0)
        val counter = HeadsetRouteReadCounter(8)
        counter.record(full, full.size, 0)
        counter.record(partial, 4, 0)
        counter.record(full, 0, 0)
        assertThrows(IllegalStateException::class.java) {
            counter.record(full, AUDIO_RECORD_ERROR_BAD_VALUE, 0)
        }
        assertEquals(6, counter.receivedFrames)
        assertEquals(3, counter.silentFrames)
        assertEquals(0, counter.discardedFrames)
        assertEquals(1, counter.frames)
        assertEquals(1, counter.nonSilentFrames)
        assertEquals(32768, counter.maxAbsSample)
    }

    @Test
    fun threshold_crossings_include_partial_reads_and_keep_first_time() {
        val counter = HeadsetRouteReadCounter(8)
        counter.record(byteArrayOf(1, 0), 2, 25)
        counter.record(byteArrayOf(0, -128), 2, 40)
        counter.record(byteArrayOf(16, 0), 2, 60)

        assertEquals(32768, counter.maxAbsSample)
        assertEquals(25L, counter.firstCrossingMs[1])
        for (threshold in listOf(2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)) {
            assertEquals(40L, counter.firstCrossingMs[threshold])
        }
    }

    // ---- builders ----

    private fun trialMap(
        id: String,
        route: String = "bluetoothSco",
        start: String = "releaseEdge",
        offset: Int? = null,
        extra: Map<String, Any?> = emptyMap(),
    ): Map<String, Any?> {
        val base = mapOf(
            "id" to id,
            "scenario" to "coldAcquisition",
            "requestedRoute" to route,
            "startCondition" to start,
            "delayedConsumptionMs" to 0,
        )
        return base + (offset?.let { mapOf("startOffsetMs" to it) } ?: emptyMap()) + extra
    }

    private fun configMap(vararg trials: Map<String, Any?>): Map<String, Any?> = mapOf(
        "schema" to "voice-audio-routing-fixtures-v1",
        "version" to 2,
        "readDeadlineMs" to 1500,
        "teardownDeadlineMs" to 1000,
        "maxFramesPerTrial" to 8,
        "postClearObservationMs" to 2000,
        "builtInMicrophoneAddress" to FakeProbePlatform.PRIMARY_ADDRESS,
        "trials" to trials.toList(),
    )

    private fun runProbeResult(platform: FakeProbePlatform, vararg trials: Map<String, Any?>): Map<String, Any?> =
        HeadsetRouteProbeRunner(platform, HeadsetRouteProbeConfig.fromMap(configMap(*trials))).run()

    private fun runProbe(platform: FakeProbePlatform, vararg trials: Map<String, Any?>): List<Map<*, *>> =
        (runProbeResult(platform, *trials)["trials"] as List<*>).map { it as Map<*, *> }

    private fun events(trial: Map<*, *>): List<Map<*, *>> =
        ((trial["eventLog"] as Map<*, *>)["events"] as List<*>).map { it as Map<*, *> }

    private fun event(trial: Map<*, *>, name: String): Map<*, *> =
        events(trial).first { it["event"] == name }

    private fun eventOffset(trial: Map<*, *>, name: String): Long? =
        events(trial).firstOrNull { it["event"] == name }?.get("offsetMs") as Long?

    /**
     * Scripted platform on a virtual clock. The communication device is the earpiece until a
     * request connects SCO after [connectDelayMs]; a clear releases it after [releaseDelayMs].
     * A clear before the connect cancels it unless [lateConnectAfterClear].
     */
    private class FakeProbePlatform(
        val connectDelayMs: Long? = 120,
        val releaseDelayMs: Long? = 60,
        val lateConnectAfterClear: Boolean = false,
    ) : HeadsetRouteProbePlatform {
        companion object {
            const val START_MS = 10_000L
            const val WALL_OFFSET_MS = 1_800_000_000_000L
            const val LOCAL_TIME = "11-12 10:00:00:000"
            const val READ_STEP_MS = 32L
            const val LIVE_SAMPLE: Short = 40
            const val PRIMARY_ADDRESS = "primary"
            const val DUPLICATE_ADDRESS = "twin"
        }

        var now = START_MS
        var mode = 0
        val calls = mutableListOf<String>()
        val recorders = mutableListOf<FakeRecorder>()
        val builtInMic = OpenWakeWordRouteDevice(21, 15, intArrayOf())
        val backMic = OpenWakeWordRouteDevice(23, 15, intArrayOf())
        private val twinMicA = OpenWakeWordRouteDevice(24, 15, intArrayOf())
        private val twinMicB = OpenWakeWordRouteDevice(25, 15, intArrayOf())
        private val addresses = mapOf(
            builtInMic to PRIMARY_ADDRESS, backMic to "back", twinMicA to DUPLICATE_ADDRESS, twinMicB to DUPLICATE_ADDRESS,
        )
        private val scoMic = OpenWakeWordRouteDevice(22, 7, intArrayOf(16000))
        private val earpiece = HeadsetRouteDevice(1, 3)
        private val scoSink = HeadsetRouteDevice(7, 9)
        var current: HeadsetRouteDevice? = earpiece
        private val scheduled = mutableListOf<Pair<Long, () -> Unit>>()
        private var pendingConnect: Pair<Long, () -> Unit>? = null
        private var listener: ((HeadsetRouteDevice?) -> Unit)? = null

        override val supported = true
        override fun elapsedRealtimeMs() = now
        override fun wallClockMs() = WALL_OFFSET_MS + now
        override fun localTime(wallClockMs: Long) = LOCAL_TIME
        override fun sleep(ms: Long) = advance(ms)
        override fun appUid() = 10274
        override fun audioMode() = mode
        override fun hasRecordPermission() = true
        override fun inputDevices() = listOf(builtInMic, backMic, twinMicA, twinMicB, scoMic)
        override fun inputAddress(device: OpenWakeWordRouteDevice) = addresses[device].orEmpty()
        override fun communicationDevice() = current

        override fun findCommunicationSink(route: OpenWakeWordSelectedRoute): HeadsetRouteCommunicationDevice {
            calls += "findCommunicationSink"
            return HeadsetRouteCommunicationDevice(scoSink.type)
        }

        override fun setCommunicationDevice(device: HeadsetRouteCommunicationDevice): Boolean {
            calls += "setCommunicationDevice"
            connectDelayMs?.let { delay -> pendingConnect = schedule(now + delay) { change(scoSink) } }
            return true
        }

        override fun clearCommunicationDevice() {
            calls += "clearCommunicationDevice"
            val pending = pendingConnect
            if (current == scoSink) {
                releaseDelayMs?.let { delay -> schedule(now + delay) { change(earpiece) } }
            } else if (pending != null && pending in scheduled) {
                if (lateConnectAfterClear) {
                    releaseDelayMs?.let { delay -> schedule(pending.first + delay) { change(earpiece) } }
                } else {
                    scheduled.remove(pending)
                }
            }
        }

        override fun listenCommunicationDevice(onChange: (HeadsetRouteDevice?) -> Unit): AutoCloseable {
            listener = onChange
            return AutoCloseable { listener = null }
        }

        override fun openRecorder(): HeadsetRouteProbeRecorder = FakeRecorder(this).also { recorders += it }

        private fun change(device: HeadsetRouteDevice) {
            current = device
            listener?.invoke(device)
        }

        private fun schedule(at: Long, action: () -> Unit): Pair<Long, () -> Unit> =
            (at to action).also { scheduled += it }

        fun advance(ms: Long) {
            val target = now + ms
            while (true) {
                val next = scheduled.filter { it.first <= target }.minByOrNull { it.first } ?: break
                scheduled.remove(next)
                now = maxOf(now, next.first)
                next.second()
            }
            now = target
        }
    }

    private class FakeRecorder(private val platform: FakeProbePlatform) : HeadsetRouteProbeRecorder {
        var preferred: OpenWakeWordRouteDevice? = null
        override val initialized = true
        override var recording = false
        override val sampleRate = 16000
        override val channelCount = 1
        override val encoding = 2

        override fun setPreferredDevice(device: OpenWakeWordRouteDevice): Boolean {
            preferred = device
            return true
        }

        override fun listenRouting(onChange: (HeadsetRouteDevice?) -> Unit) = Unit
        override fun startRecording() {
            recording = true
        }

        override fun routedDevice() = preferred?.let { HeadsetRouteDevice(it.type, it.id) }

        override fun read(buffer: ByteArray): Int {
            platform.advance(FakeProbePlatform.READ_STEP_MS)
            val live = preferred?.type == 7 && platform.current?.type == 7
            val sample = if (live) FakeProbePlatform.LIVE_SAMPLE.toInt() else 0
            for (index in buffer.indices step 2) {
                buffer[index] = (sample and 0xff).toByte()
                buffer[index + 1] = (sample shr 8).toByte()
            }
            return buffer.size
        }

        override fun stop() {
            recording = false
        }

        override fun release() = Unit
    }

    /** The JVM test's org.json (the Android stub has no toMap) as the maps and lists the probe's `fromMap` takes. */
    private fun plainValue(value: Any?): Any? = when (value) {
        is org.json.JSONObject -> value.keys().asSequence().associateWith { plainValue(value.get(it)) }
        is org.json.JSONArray -> (0 until value.length()).map { plainValue(value.get(it)) }
        else -> value
    }

    private fun namedFixtureInput(): Map<String, Any?> = mapOf(
        "schema" to "voice-audio-routing-fixtures-v1",
        "version" to 2,
        "readDeadlineMs" to 1500L,
        "teardownDeadlineMs" to 1000L,
        "maxFramesPerTrial" to NAMED_FIXTURE_MAX_FRAMES_PER_TRIAL.toLong(),
        "postClearObservationMs" to 2000L,
        "builtInMicrophoneAddress" to FakeProbePlatform.PRIMARY_ADDRESS,
        "trials" to listOf(
            namedTrial("normalModeSco"),
            namedTrial("callAlreadyActive"),
            namedTrial("routeRelease", start = "afterClearOffset", offset = 100L),
            namedTrial("playbackContinuity"),
            namedTrial("delayedConsumption", delayedMs = 100L),
            namedTrial("builtInAfterClear", route = "builtIn", start = "afterClearOffset", offset = 0L),
            namedTrial("forcedActivationExpiry", forcedDeadlineMs = 150L),
        ),
    )

    private fun namedTrial(
        id: String,
        route: String = "bluetoothSco",
        start: String = "releaseEdge",
        offset: Long? = null,
        delayedMs: Long = 0L,
        forcedDeadlineMs: Long? = null,
    ): Map<String, Any?> = mapOf(
        "id" to id,
        "scenario" to id,
        "requestedRoute" to route,
        "startCondition" to start,
        "delayedConsumptionMs" to delayedMs,
    ) + listOfNotNull(
        offset?.let { "startOffsetMs" to it },
        forcedDeadlineMs?.let { "forcedActivationDeadlineMs" to it },
    )

    private companion object {
        const val NAMED_FIXTURE_TRIAL_COUNT = 7
        const val NAMED_FIXTURE_MAX_FRAMES_PER_TRIAL = 8

        /** android.media.AudioDeviceInfo.TYPE_BLUETOOTH_SCO. */
        const val TYPE_BLUETOOTH_SCO = 7

        /** android.media.AudioManager.MODE_NORMAL and MODE_IN_COMMUNICATION. */
        const val MODE_NORMAL = 0
        const val MODE_IN_COMMUNICATION = 2
        const val INVALID_MODE = -1

        /** android.media.AudioRecord.ERROR_BAD_VALUE. */
        const val AUDIO_RECORD_ERROR_BAD_VALUE = -3
    }
}
