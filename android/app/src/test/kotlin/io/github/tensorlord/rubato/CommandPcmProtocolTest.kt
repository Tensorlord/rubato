package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Expected values are written from the wire contract, not derived from the code. */
class CommandPcmProtocolTest {
    private fun openArguments() = mutableMapOf<String, Any?>(
        "schemaVersion" to 1, "purpose" to "command", "trigger" to "explicit", "utteranceMaxMs" to 10_000,
    )

    @Test
    fun a_complete_open_request_is_parsed() {
        val request = CommandPcmProtocol.parseOpen(openArguments())
        assertEquals(CommandPcmProtocol.OpenRequest(PcmCapturePurpose.COMMAND, CommandStartTrigger.EXPLICIT, 10_000L), request)
        val wake = openArguments().apply { put("purpose", "wake"); put("trigger", "automatic") }
        assertEquals(
            CommandPcmProtocol.OpenRequest(PcmCapturePurpose.WAKE, CommandStartTrigger.AUTOMATIC, 10_000L),
            CommandPcmProtocol.parseOpen(wake),
        )
    }

    @Test
    fun the_lease_generation_tag_is_optional_and_numeric() {
        assertEquals(CommandRouteLifecycle.NO_CAPTURE, CommandPcmProtocol.parseOpen(openArguments())!!.captureGeneration)
        assertEquals(7L, CommandPcmProtocol.parseOpen(openArguments().apply { put("captureGeneration", 7) })!!.captureGeneration)
        assertNull(CommandPcmProtocol.parseOpen(openArguments().apply { put("captureGeneration", "7") }))
    }

    @Test
    fun the_wake_intent_of_a_finished_command_is_optional_and_boolean() {
        assertEquals(true, CommandPcmProtocol.parseWakeWanted(mapOf("wakeWanted" to true)))
        assertEquals(false, CommandPcmProtocol.parseWakeWanted(mapOf("wakeWanted" to false)))
        assertNull(CommandPcmProtocol.parseWakeWanted(null))
        assertNull(CommandPcmProtocol.parseWakeWanted(emptyMap<String, Any?>()))
        assertNull(CommandPcmProtocol.parseWakeWanted(mapOf("wakeWanted" to "true")))
    }

    @Test
    fun an_open_request_with_one_wrong_field_is_rejected() {
        val mutations = listOf<(MutableMap<String, Any?>) -> Unit>(
            { it["schemaVersion"] = 2 }, { it.remove("schemaVersion") }, { it["purpose"] = "other" },
            { it.remove("purpose") }, { it["trigger"] = "manual" }, { it["utteranceMaxMs"] = 0 },
            { it["utteranceMaxMs"] = "10000" }, { it.remove("utteranceMaxMs") },
        )
        for (mutate in mutations) assertNull(CommandPcmProtocol.parseOpen(openArguments().also(mutate)))
        assertNull(CommandPcmProtocol.parseOpen("not a map"))
    }

    @Test
    fun acknowledgement_names_purpose_generation_and_sequence() {
        assertEquals(
            CommandPcmProtocol.Acknowledgement(PcmCapturePurpose.WAKE, 7L, 3L),
            CommandPcmProtocol.parseAcknowledgement(mapOf("purpose" to "wake", "generation" to 7, "sequence" to 3L)),
        )
        assertNull(CommandPcmProtocol.parseAcknowledgement(mapOf("purpose" to "wake", "generation" to 7)))
        assertNull(CommandPcmProtocol.parseAcknowledgement(mapOf("purpose" to "x", "generation" to 7, "sequence" to 3)))
    }

    @Test
    fun replies_carry_the_actual_route_and_the_negotiated_limits() {
        val configuration = PcmTransportConfiguration.parse(transportValues(transportCaseRows().getValue("valid")), 10_000)
        assertEquals(
            mapOf(
                "status" to "started", "schemaVersion" to 1, "purpose" to "command", "generation" to 4L,
                "route" to "bluetooth_sco", "phoneFallback" to false, "inputVerified" to true,
                "batchSamples" to 1280, "maxOutstandingCredits" to 8,
            ),
            CommandPcmProtocol.encode(
                PcmOpenReply.Started(PcmCapturePurpose.COMMAND, 4L, CommandPcmTransport.ROUTE_SCO, false, true),
                configuration,
            ),
        )
        assertEquals(mapOf("status" to "built_in_path"), CommandPcmProtocol.encode(PcmOpenReply.BuiltInPath, configuration))
        assertEquals(
            mapOf("status" to "not_in_use", "reason" to "rollout_disabled"),
            CommandPcmProtocol.encode(PcmOpenReply.NotInUse("rollout_disabled"), configuration),
        )
        assertEquals(
            mapOf("status" to "unavailable", "reason" to "permission"),
            CommandPcmProtocol.encode(PcmOpenReply.Unavailable("permission"), configuration),
        )
    }

    @Test
    fun routing_tells_dart_whether_a_tagged_command_start_reaches_the_route_lifecycle() {
        assertEquals(
            mapOf("inUse" to true),
            CommandPcmProtocol.routing(CommandRouteAvailability.Available(validRoutingConfiguration())),
        )
        val reasons = mapOf(
            CommandRouteUnavailability.API_LEVEL to "api_level",
            CommandRouteUnavailability.MANIFEST_REJECTED to "manifest_rejected",
            CommandRouteUnavailability.ROLLOUT_DISABLED to "rollout_disabled",
        )
        for ((reason, token) in reasons) {
            assertEquals(
                mapOf("inUse" to false, "reason" to token),
                CommandPcmProtocol.routing(CommandRouteAvailability.Unavailable(reason)),
            )
        }
    }

    @Test
    fun a_routing_query_names_the_positive_utterance_cap() {
        assertEquals(10_000L, CommandPcmProtocol.parseRoutingQuery(mapOf("utteranceMaxMs" to 10_000)))
        assertNull(CommandPcmProtocol.parseRoutingQuery(mapOf("utteranceMaxMs" to 0)))
        assertNull(CommandPcmProtocol.parseRoutingQuery(mapOf("utteranceMaxMs" to "10000")))
        assertNull(CommandPcmProtocol.parseRoutingQuery(null))
    }
}
