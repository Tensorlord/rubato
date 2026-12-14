package io.github.tensorlord.rubato

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class PcmTransportConfigurationTest {
    @Test
    fun manifest_cases_require_batch_credit_and_byte_values_that_fit_the_global_budget() {
        for ((name, fields) in transportCaseRows()) {
            val result = runCatching { PcmTransportConfiguration.parse(transportValues(fields), fields[4].toLong()) }
            if (fields[5] == "accept") {
                val config = result.getOrElse { throw AssertionError("$name unexpectedly rejected", it) }
                assertEquals(name, fields[1].toInt(), config.batchSamples)
                assertEquals(name, fields[2].toInt(), config.maxOutstandingCredits)
                assertEquals(name, fields[3].toLong(), config.maxOutstandingBytes)
            } else if (result.exceptionOrNull() !is IllegalArgumentException) {
                fail("$name was not rejected as an invalid manifest")
            }
        }
    }

    @Test
    fun byte_budget_reserves_the_bounded_utterance_accumulation_and_charges_each_batch_for_every_copy() {
        val config = PcmTransportConfiguration.parse(transportValues(transportCaseRows().getValue("valid")), 10_000)
        assertEquals(1_280_000L, config.utteranceAccumulationBytes)
        assertEquals(12_800L, config.batchChargeBytes)
        assertEquals(120_000L, config.transportBytes)
    }

    @Test
    fun packaged_manifest_is_accepted_for_the_application_utterance_cap() {
        val values = packagedTransportValues()
        assertEquals("pcm-transport-v1", values["schema"])
        PcmTransportConfiguration.parse(values, 10_000)
        for (required in listOf("batchSamples", "maxOutstandingCredits", "maxOutstandingBytes")) {
            assertTrue(required, values.containsKey(required))
            val without = values - required
            assertTrue(required, runCatching { PcmTransportConfiguration.parse(without, 10_000) }.exceptionOrNull() is IllegalArgumentException)
        }
        assertFalse(values.containsKey("headsetCommandCaptureEnabled"))
    }

    private fun packagedTransportValues(): Map<String, Any?> {
        val text = File("src/main/assets/${PcmTransportConfiguration.ASSET_NAME}").readText()
        val body = text.trim().removePrefix("{").removeSuffix("}")
        return body.split(",").filter { it.isNotBlank() }.associate { member ->
            val key = member.substringBefore(":").trim().removeSurrounding("\"")
            val raw = member.substringAfter(":").trim()
            key to (raw.toLongOrNull() ?: raw.removeSurrounding("\""))
        }
    }
}

/**
 * Independently authored synthetic manifests; a dash means the field is absent.
 * Row: schema|batchSamples|maxOutstandingCredits|maxOutstandingBytes|utteranceCapMs|expected
 * 10 s at 16 kHz is 160000 samples; the accumulation reserve is 160000 * 4 bytes * 2 copies = 1280000.
 * One batch charges batchSamples * 10 bytes (read 2, conversion 2, payload 2, Dart float 4).
 */
internal fun transportCaseRows(): Map<String, List<String>> = mapOf(
    "valid" to "pcm-transport-v1|1280|8|1400000|10000|accept",
    "tight" to "pcm-transport-v1|1280|2|1310000|10000|accept",
    "exactFit" to "pcm-transport-v1|1280|8|1382400|10000|accept",
    "missingBatch" to "pcm-transport-v1|-|8|1400000|10000|reject",
    "missingCredits" to "pcm-transport-v1|1280|-|1400000|10000|reject",
    "missingBytes" to "pcm-transport-v1|1280|8|-|10000|reject",
    "wrongSchema" to "unsupported|1280|8|1400000|10000|reject",
    "zeroBatch" to "pcm-transport-v1|0|8|1400000|10000|reject",
    "zeroCredits" to "pcm-transport-v1|1280|0|1400000|10000|reject",
    "oversizedBatch" to "pcm-transport-v1|16001|8|99999999|10000|reject",
    "fractionalBatch" to "pcm-transport-v1|1280.5|8|1400000|10000|reject",
    "bytesBelowCreditedBatches" to "pcm-transport-v1|1280|8|1382399|10000|reject",
    "bytesBelowUtterance" to "pcm-transport-v1|1280|1|1280000|10000|reject",
).mapValues { it.value.split("|") }

internal fun transportValues(fields: List<String>): Map<String, Any?> {
    val values = mutableMapOf<String, Any?>("schema" to fields[0])
    listOf("batchSamples", "maxOutstandingCredits", "maxOutstandingBytes").forEachIndexed { index, key ->
        val token = fields[index + 1]
        if (token != "-") values[key] = token.toLongOrNull() ?: token.toDoubleOrNull() ?: token
    }
    return values
}
