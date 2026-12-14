package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.fail
import org.junit.Test

private object PersonalWakeWordManifestFixture {
    private const val SCHEMA = "personal-wake-word-runtime"
    private const val SCHEMA_VERSION = 2
    private const val MODEL_VERSION = "1.4.2"
    private const val THRESHOLD = 0.73
    private const val WARMUP_STEPS = 9L
    private const val VALID_COOLDOWN_SAMPLES = 256L
    private const val OTHER_MODEL_ASSET = "assets/models/other/test-fixtures/model.tflite"
    private const val RETIRED_OPEN_WAKE_WORD_CLASSIFIER_ASSET =
        "assets/models/openwakeword/hey_jarvis_v0.1.tflite"
    private const val RETIRED_SHERPA_CLASSIFIER_ASSET =
        "assets/models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20/classifier.tflite"
    const val VALID_ADMISSION_CAPACITY = 8
    const val EXPECTED_VALID_COOLDOWN_SAMPLES = 256L

    private val personalModelAsset =
        "${PersonalWakeWordAssetPathPolicy.PERSONAL_ASSET_ROOT}test-fixtures/model.tflite"

    fun withCooldown(cooldownSamples: Long): Map<String, Any> = mapOf(
        "schema" to SCHEMA,
        "version" to SCHEMA_VERSION,
        "modelVersion" to MODEL_VERSION,
        "melAsset" to personalModelAsset,
        "embeddingAsset" to personalModelAsset,
        "classifierAsset" to personalModelAsset,
        "threshold" to THRESHOLD,
        "warmupSteps" to WARMUP_STEPS,
        "cooldownSamples" to cooldownSamples,
    )

    val valid: Map<String, Any>
        get() = withCooldown(VALID_COOLDOWN_SAMPLES)

    val validRuntime: Map<String, Any>
        get() = valid + ("maxPendingAdmissions" to VALID_ADMISSION_CAPACITY)

    val genericRuntime: Map<String, Any>
        get() = mapOf(
            "schema" to "open-wake-word-runtime-v1",
            "threshold" to THRESHOLD,
            "requiredScoreCount" to WARMUP_STEPS,
            "maxPendingAdmissions" to VALID_ADMISSION_CAPACITY,
        )

    val missingClassifierAsset: Map<String, Any>
        get() = valid - "classifierAsset"

    val otherRootAsset: Map<String, Any>
        get() = valid + ("melAsset" to OTHER_MODEL_ASSET)

    val normalizedPathEscapeAsset: Map<String, Any>
        get() = valid + (
            "melAsset" to
                "${PersonalWakeWordAssetPathPolicy.PERSONAL_ASSET_ROOT}../other/model.tflite"
        )

    val fractionalWarmupSteps: Map<String, Any>
        get() = valid + ("warmupSteps" to 1.5)

    val negativeCooldownSamples: Map<String, Any>
        get() = valid + ("cooldownSamples" to -1L)

    val invalidThreshold: Map<String, Any>
        get() = valid + ("threshold" to 1.1)

    val personalManifestWithRetiredOpenWakeWordClassifier: Map<String, Any>
        get() = valid + ("classifierAsset" to RETIRED_OPEN_WAKE_WORD_CLASSIFIER_ASSET)

    val personalManifestWithRetiredSherpaClassifier: Map<String, Any>
        get() = valid + ("classifierAsset" to RETIRED_SHERPA_CLASSIFIER_ASSET)
}

class PersonalWakeWordConfigurationTest {
    private fun assertManifestRejected(
        manifest: Map<String, Any?>,
        case: String = "malformed personal manifest",
    ) {
        try {
            PersonalWakeWordConfiguration.parse(manifest)
            fail("$case must be rejected")
        } catch (_: IllegalArgumentException) {
            // Expected: native validation fails before model selection.
        }
    }

    @Test
    fun acceptsInRootPersonalAssetsThroughTheRuntimeConfiguration() {
        val configuration = OpenWakeWordRuntimeConfiguration.parse(
            PersonalWakeWordManifestFixture.validRuntime,
        )

        assertEquals(
            PersonalWakeWordManifestFixture.EXPECTED_VALID_COOLDOWN_SAMPLES,
            configuration.personal.cooldownSamples,
        )
        assertEquals(
            PersonalWakeWordManifestFixture.VALID_ADMISSION_CAPACITY,
            configuration.maxPendingAdmissions,
        )
    }

    @Test
    fun acceptsMaxCooldownWithoutMakingTheNextWakeSampleNegative() {
        val configuration = PersonalWakeWordConfiguration.parse(
            PersonalWakeWordManifestFixture.withCooldown(Long.MAX_VALUE),
        )
        val sampleEnd = OpenWakeWordCooldownPolicy.sampleEndForStep(0L)

        val nextWakeSample = OpenWakeWordCooldownPolicy.nextWakeSample(
            sampleEnd,
            configuration.cooldownSamples,
        )

        assertEquals(Long.MAX_VALUE, nextWakeSample)
        assertFalse(sampleEnd >= nextWakeSample)
    }

    @Test
    fun rejectsGenericRuntimeFixtureBeforeModelSelection() {
        try {
            OpenWakeWordRuntimeConfiguration.parse(
                PersonalWakeWordManifestFixture.genericRuntime,
            )
            fail("generic runtime must not be accepted")
        } catch (_: IllegalArgumentException) {
            // Expected: only the personal runtime schema is eligible.
        }
    }

    @Test
    fun acceptsSemanticModelVersionsAndBothChannelIntegerTypes() {
        val valid = PersonalWakeWordManifestFixture.valid
        listOf(
            valid + ("modelVersion" to "0.0.0"),
            valid + ("modelVersion" to "10.20.30"),
            // 32 characters, the longest accepted value.
            valid + ("modelVersion" to "1111111111.1111111111.1111111111"),
            valid + ("version" to 2L),
        ).forEach { PersonalWakeWordConfiguration.parse(it) }
    }

    @Test
    fun rejectsManifestOfAnotherSchemaOrSchemaVersion() {
        val valid = PersonalWakeWordManifestFixture.valid
        mapOf(
            "earlier schema spelling" to valid + ("schema" to "personal-wake-word-runtime-v1"),
            "missing schema" to valid - "schema",
            "earlier schema version" to valid + ("version" to 1),
            "later schema version" to valid + ("version" to 3),
            "missing schema version" to valid - "version",
            "textual schema version" to valid + ("version" to "2"),
            "fractional-typed schema version" to valid + ("version" to 2.0),
            "boolean schema version" to valid + ("version" to true),
        ).forEach { (case, manifest) -> assertManifestRejected(manifest, case) }
    }

    @Test
    fun rejectsManifestWithMissingOrNonTextModelVersion() {
        val valid = PersonalWakeWordManifestFixture.valid
        mapOf(
            "missing model version" to valid - "modelVersion",
            "null model version" to valid + ("modelVersion" to null),
            "numeric model version" to valid + ("modelVersion" to 1),
        ).forEach { (case, manifest) -> assertManifestRejected(manifest, case) }
    }

    @Test
    fun rejectsManifestWithMalformedModelVersion() {
        listOf(
            "",
            "1.4",
            "1.4.2.0",
            "1..2",
            "v1.4.2",
            "01.4.2",
            "1.04.2",
            "1.4.02",
            "-1.4.2",
            "1.4.2-rc1",
            "1.4.2+build",
            "1,4,2",
            " 1.4.2",
            "1.4.2 ",
            "1.4.2\n",
            "1.4.2\n[voice] injected",
            // Fullwidth digit one and Arabic-Indic digit four.
            "\uFF11.4.2",
            "1.\u0664.2",
            // 33 characters, one above the longest accepted value.
            "11111111111.1111111111.1111111111",
        ).forEach { modelVersion ->
            assertManifestRejected(
                PersonalWakeWordManifestFixture.valid + ("modelVersion" to modelVersion),
                "model version \"$modelVersion\"",
            )
        }
    }

    @Test
    fun rejectsManifestWithMissingModelAsset() {
        assertManifestRejected(PersonalWakeWordManifestFixture.missingClassifierAsset)
    }

    @Test
    fun rejectsManifestWithAssetOutsideThePersonalRoot() {
        assertManifestRejected(PersonalWakeWordManifestFixture.otherRootAsset)
    }

    @Test
    fun rejectsManifestWithPathThatNormalizesOutsideThePersonalRoot() {
        assertManifestRejected(PersonalWakeWordManifestFixture.normalizedPathEscapeAsset)
    }

    @Test
    fun rejectsManifestWithFractionalTriggerCount() {
        assertManifestRejected(PersonalWakeWordManifestFixture.fractionalWarmupSteps)
    }

    @Test
    fun rejectsManifestWithOutOfRangeTriggerCount() {
        assertManifestRejected(PersonalWakeWordManifestFixture.negativeCooldownSamples)
    }

    @Test
    fun rejectsManifestWithInvalidThreshold() {
        assertManifestRejected(PersonalWakeWordManifestFixture.invalidThreshold)
    }

    @Test
    fun rejectsPersonalManifestThatPointsToRetiredOpenWakeWordClassifier() {
        assertManifestRejected(
            PersonalWakeWordManifestFixture.personalManifestWithRetiredOpenWakeWordClassifier,
        )
    }

    @Test
    fun rejectsPersonalManifestThatPointsToRetiredSherpaClassifier() {
        assertManifestRejected(
            PersonalWakeWordManifestFixture.personalManifestWithRetiredSherpaClassifier,
        )
    }
}
