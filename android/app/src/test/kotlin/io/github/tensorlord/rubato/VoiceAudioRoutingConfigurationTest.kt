package io.github.tensorlord.rubato

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class VoiceAudioRoutingConfigurationTest {
    @Test
    fun manifest_cases_enforce_required_values_ordering_budgets_and_rollout_flag() {
        for ((name, fields) in routingCaseRows()) {
            val result = runCatching {
                VoiceAudioRoutingConfiguration.parse(routingValues(fields), routingDeadlines(fields), fields[10].toLong())
            }
            if (fields[11] == "accept") {
                val config = result.getOrElse { throw AssertionError("$name unexpectedly rejected", it) }
                assertEquals(name, fields[6].toLong(), config.firstLiveFrameDeadlineMs)
                assertEquals(name, fields[3].toLong(), config.routeReleaseDeadlineMs)
                assertEquals(name, fields[9].toBoolean(), config.headsetCommandCaptureEnabled)
            } else if (result.exceptionOrNull() !is IllegalArgumentException) {
                fail("$name was not rejected as an invalid manifest")
            }
        }
    }

    /**
     * The packaged manifest is the
     * configuration with headset command capture enabled and a first-live-frame deadline of 3000; it holds no amplitude
     * threshold. The other inputs are measured values.
     */
    @Test
    fun packaged_manifest_is_accepted_with_its_values_and_rollout_on() {
        val values = flatJsonObject(File("src/main/assets/${VoiceAudioRoutingConfiguration.ASSET_NAME}").readText())
        val expected = mapOf<String, Any?>(
            "schema" to "voice-audio-routing-v2",
            "routeReleaseDeadlineMs" to 1000L,
            "routeQuietIntervalMs" to 750L,
            "wakeRearmWithoutReleaseDeadlineMs" to 2000L,
            "automaticAcquisitionAttemptsPerEligibilityEvent" to 1L,
            "unknownStateSnapshotRetries" to 0L,
            "firstLiveFrameDeadlineMs" to 3000L,
            "headsetCommandCaptureEnabled" to true,
        )
        assertEquals(expected, values)
        // Capture deadlines of audio_capture.json (teardown 1000, activation 1500) and the 10 s utterance cap.
        val config = VoiceAudioRoutingConfiguration.parse(values, CaptureDeadlines(1000, 1500), 10_000)
        assertEquals(3000L, config.firstLiveFrameDeadlineMs)
        assertTrue(config.headsetCommandCaptureEnabled)
        assertEquals(
            CommandRouteAvailability.Available(config),
            CommandRouteAvailability.evaluate(CommandRouteAvailability.MIN_COMMUNICATION_DEVICE_API) { config },
        )
    }

    @Test
    fun fields_of_the_earlier_schema_are_rejected_not_ignored() {
        val row = routingCaseRows().single { it.first == "valid" }.second
        val deadlines = routingDeadlines(row)
        val cap = row[10].toLong()
        val valid = routingValues(row)
        // The removed loudness threshold and the earlier name of the deadline never pass beside the current fields.
        for (extra in listOf("nonSilentSampleThreshold" to 512L, "firstNonSilentAudioDeadlineMs" to 3000L)) {
            val failure = runCatching { VoiceAudioRoutingConfiguration.parse(valid + extra, deadlines, cap) }
                .exceptionOrNull()
            assertTrue(extra.first, failure is IllegalArgumentException)
        }
        // The earlier name alone does not stand in for the current one.
        val renamed = valid - "firstLiveFrameDeadlineMs" + ("firstNonSilentAudioDeadlineMs" to 2500L)
        assertTrue(runCatching { VoiceAudioRoutingConfiguration.parse(renamed, deadlines, cap) }.exceptionOrNull()
            is IllegalArgumentException)
    }

    /** Reads the manifest's one flat object of string, integer and boolean members. */
    private fun flatJsonObject(text: String): Map<String, Any?> {
        val body = text.trim().removePrefix("{").removeSuffix("}")
        return body.split(",").filter { it.isNotBlank() }.associate { member ->
            val key = member.substringBefore(":").trim().removeSurrounding("\"")
            val raw = member.substringAfter(":").trim()
            key to (raw.toLongOrNull() ?: raw.toBooleanStrictOrNull() ?: raw.removeSurrounding("\""))
        }
    }
}
