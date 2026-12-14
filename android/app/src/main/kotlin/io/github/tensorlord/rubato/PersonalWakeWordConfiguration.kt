package io.github.tensorlord.rubato

/**
 * Identity of the personal runtime manifest. The Dart reader
 * (`personal_wake_word.dart`) accepts the same schema, version and model
 * version grammar.
 */
internal object OpenWakeWordRuntimeSchema {
    const val PERSONAL = "personal-wake-word-runtime"
    const val PERSONAL_VERSION = 2
}

/** `MAJOR.MINOR.PATCH`: three ASCII decimal numbers without leading zeros. */
internal object PersonalWakeWordModelVersionPolicy {
    /** Checked before the grammar. */
    private const val MAXIMUM_CHARACTERS = 32
    private val GRAMMAR = Regex("""(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)""")

    fun accepts(version: String): Boolean =
        version.length <= MAXIMUM_CHARACTERS && GRAMMAR.matches(version)
}

/** Native boundary policy for opaque personal-manifest asset references. */
internal object PersonalWakeWordAssetPathPolicy {
    const val PERSONAL_ASSET_ROOT = "assets/models/personal/"

    fun accepts(path: String): Boolean =
        path.startsWith(PERSONAL_ASSET_ROOT) &&
            !path.contains('\\') &&
            path.split('/').all { segment ->
                segment.isNotEmpty() &&
                    segment != "." &&
                    segment != ".." &&
                    segment == segment.trim()
            }
}

/** Arithmetic policy for the personal detector's sample-based cooldown. */
internal object OpenWakeWordCooldownPolicy {
    const val DETECTION_WINDOW_SAMPLES = 1_280L

    fun sampleEndForStep(step: Long): Long {
        require(step >= 0L) { "detector step must be non-negative" }
        return Math.multiplyExact(Math.addExact(step, 1L), DETECTION_WINDOW_SAMPLES)
    }

    fun nextWakeSample(sampleEnd: Long, cooldownSamples: Long): Long {
        require(sampleEnd >= 0L) { "sample end must be non-negative" }
        require(cooldownSamples >= 0L) { "cooldown must be non-negative" }
        val remaining = Long.MAX_VALUE - sampleEnd
        return if (cooldownSamples > remaining) Long.MAX_VALUE else sampleEnd + cooldownSamples
    }
}

/** Opaque local manual-test manifest, validated before any model is opened. */
internal data class PersonalWakeWordConfiguration(
    val melAsset: String,
    val embeddingAsset: String,
    val classifierAsset: String,
    val threshold: Float,
    val warmupSteps: Long,
    val cooldownSamples: Long,
) {
    /**
     * How many steps `warmupSteps` falls short of the model's first fully real
     * classifier input (`N + 8`), or 0 when it covers it. A shortfall is not a
     * load refusal: the caller logs a warning and
     * loads, and a wake before the minimum may be scored on seeded history.
     * The cooldown is counted in samples from the detection step, so it does
     * not depend on the window count.
     */
    fun warmupShortfall(geometry: OpenWakeWordClassifierGeometry): Long {
        val minimum = OpenWakeWordWarmupPolicy.minimumWarmupSteps(geometry.windowCount)
        return if (warmupSteps >= minimum) 0L else minimum - warmupSteps
    }

    companion object {
        fun parse(value: Any): PersonalWakeWordConfiguration {
            val fields = value as? Map<*, *>
                ?: throw IllegalArgumentException("model configuration must be an object")
            require(fields["schema"] == OpenWakeWordRuntimeSchema.PERSONAL) { "unsupported model configuration" }
            // A platform-channel integer arrives as Int or Long; no other value equals either.
            val version = fields["version"]
            require(
                version == OpenWakeWordRuntimeSchema.PERSONAL_VERSION ||
                    version == OpenWakeWordRuntimeSchema.PERSONAL_VERSION.toLong(),
            ) { "unsupported model configuration version" }
            val modelVersion = fields["modelVersion"] as? String
                ?: throw IllegalArgumentException("missing model version")
            require(PersonalWakeWordModelVersionPolicy.accepts(modelVersion)) { "invalid model version" }
            fun asset(key: String): String {
                val path = fields[key] as? String ?: throw IllegalArgumentException("missing model asset")
                require(PersonalWakeWordAssetPathPolicy.accepts(path)) { "invalid personal model asset" }
                return path
            }
            fun count(key: String): Long {
                val number = fields[key] as? Number ?: throw IllegalArgumentException("missing trigger count")
                val count = number.toLong()
                require(count >= 0 && count.toDouble() == number.toDouble()) { "invalid trigger count" }
                return count
            }
            val threshold = (fields["threshold"] as? Number)?.toFloat()
                ?: throw IllegalArgumentException("missing threshold")
            require(threshold.isFinite() && threshold > 0f && threshold <= 1f) { "invalid threshold" }
            return PersonalWakeWordConfiguration(asset("melAsset"), asset("embeddingAsset"), asset("classifierAsset"), threshold, count("warmupSteps"), count("cooldownSamples"))
        }
    }
}

/** Validated trigger/admission contract sent by the Dart configuration seam. */
internal data class OpenWakeWordRuntimeConfiguration(
    val personal: PersonalWakeWordConfiguration,
    val maxPendingAdmissions: Int,
) {
    companion object {
        private const val SCHEMA_FIELD = "schema"
        private const val MAX_PENDING_ADMISSIONS_FIELD = "maxPendingAdmissions"
        fun parse(value: Any?): OpenWakeWordRuntimeConfiguration {
            val fields = value as? Map<*, *>
                ?: throw IllegalArgumentException("runtime configuration must be an object")
            require(fields[SCHEMA_FIELD] == OpenWakeWordRuntimeSchema.PERSONAL) {
                "unsupported runtime configuration"
            }
            return OpenWakeWordRuntimeConfiguration(
                personal = PersonalWakeWordConfiguration.parse(fields),
                maxPendingAdmissions = pendingCapacity(fields),
            )
        }

        private fun positiveCount(fields: Map<*, *>, key: String): Long {
            val value = integer(fields, key)
            require(value > 0L) { "invalid runtime count" }
            return value
        }

        private fun pendingCapacity(fields: Map<*, *>): Int {
            val value = positiveCount(fields, MAX_PENDING_ADMISSIONS_FIELD)
            require(value <= Int.MAX_VALUE.toLong()) { "invalid pending capacity" }
            return value.toInt()
        }

        private fun integer(fields: Map<*, *>, key: String): Long {
            val number = fields[key] as? Number
                ?: throw IllegalArgumentException("missing runtime count")
            val value = number.toLong()
            require(value.toDouble() == number.toDouble()) { "invalid runtime count" }
            return value
        }
    }
}
