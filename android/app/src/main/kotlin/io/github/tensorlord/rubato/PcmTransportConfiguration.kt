package io.github.tensorlord.rubato

import android.content.Context
import org.json.JSONObject

/**
 * Capacity of the native-to-Dart PCM transport. Every value comes from the
 * `pcm_transport.json` manifest; a missing or inconsistent value rejects it.
 *
 * The global byte limit covers the transport copies of all live and retired
 * generations plus the bounded utterance accumulation of the Dart consumer.
 */
internal data class PcmTransportConfiguration(
    val batchSamples: Int,
    val maxOutstandingCredits: Int,
    val maxOutstandingBytes: Long,
    val utteranceAccumulationBytes: Long,
) {
    /** Bytes one reserved batch charges against the ledger for every copy it makes until it is acknowledged. */
    val batchChargeBytes: Long get() = batchSamples.toLong() * RETAINED_BYTES_PER_SAMPLE

    /** Byte limit of the ledger: the global limit without the utterance accumulation. */
    val transportBytes: Long get() = maxOutstandingBytes - utteranceAccumulationBytes

    companion object {
        const val ASSET_NAME = "pcm_transport.json"
        private const val SCHEMA = "pcm-transport-v1"
        const val SAMPLE_RATE = 16_000
        private const val MAX_BATCH_SAMPLES = 16_000L

        // Retained copies per sample until acknowledged: the 16-bit read buffer (2), the converted
        // sample array (2), the channel payload (2) and the Dart 32-bit float frame (4) are all
        // charged to every reserved batch; the read and conversion copies are charged although
        // only one frame of them exists at a time, which keeps the bound conservative.
        const val RETAINED_BYTES_PER_SAMPLE = 10L

        // Dart accumulation of one utterance: 32-bit samples, once while accumulating and once
        // for the concatenated result.
        private const val UTTERANCE_BYTES_PER_SAMPLE = 4L
        private const val UTTERANCE_COPIES = 2L

        fun load(context: Context, utteranceMaxMs: Long): PcmTransportConfiguration {
            val text = context.assets.open(ASSET_NAME).bufferedReader().use { it.readText() }
            val json = JSONObject(text.removePrefix("\uFEFF"))
            val values = mutableMapOf<String, Any?>()
            val keys = json.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                values[key] = json.get(key)
            }
            return parse(values, utteranceMaxMs)
        }

        fun utteranceAccumulationBytes(utteranceMaxMs: Long): Long {
            require(utteranceMaxMs > 0) { "invalid utterance cap" }
            val samples = Math.multiplyExact(utteranceMaxMs, SAMPLE_RATE.toLong()) / 1000
            return Math.multiplyExact(Math.multiplyExact(samples, UTTERANCE_BYTES_PER_SAMPLE), UTTERANCE_COPIES)
        }

        fun parse(values: Map<String, Any?>, utteranceMaxMs: Long): PcmTransportConfiguration {
            require(values["schema"] == SCHEMA) { "unsupported transport schema" }
            fun positive(key: String): Long {
                val value = values[key]
                require(value is Int || value is Long) { "missing or invalid $key" }
                return (value as Number).toLong().also { require(it > 0) { "invalid $key" } }
            }

            val batchSamples = positive("batchSamples")
            val credits = positive("maxOutstandingCredits")
            val bytes = positive("maxOutstandingBytes")
            require(batchSamples <= MAX_BATCH_SAMPLES) { "batchSamples exceeds the supported batch size" }
            require(credits <= Int.MAX_VALUE) { "invalid maxOutstandingCredits" }
            val utteranceBytes = utteranceAccumulationBytes(utteranceMaxMs)
            val transportBytes = bytes - utteranceBytes
            val batchCharge = batchSamples * RETAINED_BYTES_PER_SAMPLE
            // The credit count must be the binding bound: all credits must fit in the transport budget.
            require(transportBytes > 0 && Math.multiplyExact(credits, batchCharge) <= transportBytes) {
                "maxOutstandingBytes cannot hold the credited batches and one utterance"
            }
            return PcmTransportConfiguration(batchSamples.toInt(), credits.toInt(), bytes, utteranceBytes)
        }
    }
}
