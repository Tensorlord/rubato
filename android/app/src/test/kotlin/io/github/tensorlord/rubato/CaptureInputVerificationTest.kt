package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Test

class CaptureInputVerificationTest {
    private data class Candidate(val id: Int, val type: Int, val address: String)
    private val cases = javaClass.getResourceAsStream("/capture_input_cases.yaml")!!
        .bufferedReader().readLines().map { it.removePrefix("\uFEFF") }.filter { it.contains(":") && !it.startsWith("#") }
        .associate { line -> line.substringBefore(":").trim() to line.substringAfter(":").trim() }

    private fun format(name: String): CapturePcmFormat {
        val values = cases.getValue(name).split("|").map(String::toInt)
        return CapturePcmFormat(values[0], values[1], values[2])
    }

    private fun device(name: String): CaptureInputDevice {
        val values = cases.getValue(name).split("|").map(String::toInt)
        return CaptureInputDevice(values[0], values[1])
    }

    @Test
    fun selects_only_the_unique_address_matched_built_in_input() {
        listOf("builtInSelection", "builtInSelectionMissing", "builtInSelectionAmbiguous").forEach { name ->
            val fields = cases.getValue(name).split("|")
            val candidates = fields[1].split(";").map {
                val parts = it.split(",")
                Candidate(parts[0].toInt(), parts[1].toInt(), parts[2])
            }
            val selected = selectBuiltInInput(candidates, fields[0], { it.type }, { it.address })
            assertEquals(name, fields[2].takeUnless { it == "null" }?.toInt(), selected?.id)
        }
    }

    @Test
    fun delayed_built_in_route_is_unverifiable_until_selected_input_is_observed() {
        val verifier = PlatformCaptureInputKindVerifier()
        val snapshot = CaptureRecordingSnapshot(null, null, null, null, selectedBuiltInDeviceId = 2)
        val expected = cases.getValue("builtInDelayed").split("|").map(InputKindVerification::valueOf)
        assertEquals(expected, listOf(
            verifier.verify(CaptureInputKind.BUILT_IN, null, snapshot),
            verifier.verify(CaptureInputKind.BUILT_IN, null, snapshot.copy(input = CaptureInputDevice(2, 15))),
        ))
    }

    @Test
    fun input_kind_and_client_pcm_are_verified_independently_of_device_format() {
        assertEquals("1", cases.getValue("version"))
        listOf(
            "scoVerified", "scoDelayedRoute", "scoWrongRoute", "scoFormatError",
            "scoSilenced", "wakeUnverified", "wakeMismatch", "wakeVerified", "wakeWrongBuiltIn", "wakeOtherInput", "wakeNullRoute",
        ).forEach { name ->
            val value = cases.getValue(name).split("|")
            val kind = if (value[0] == "builtIn") CaptureInputKind.BUILT_IN else CaptureInputKind.BLUETOOTH_SCO
            fun integer(index: Int): Int? = value[index].takeUnless { it == "null" }?.toInt()
            val observed = integer(2)?.let { CaptureInputDevice(it, integer(3)!!) }
            val admission = CaptureAdmissionVerifier(
                PlatformCaptureInputKindVerifier(), kind, integer(1), format("expectedClientFormat"),
            ).assess(
                CaptureRecordingSnapshot(
                    observed,
                    CapturePcmFormat(integer(4)!!, integer(5)!!, integer(6)!!),
                    format("convertedDeviceFormat"),
                    value[7].toBooleanStrict(),
                    selectedBuiltInDeviceId = if (kind == CaptureInputKind.BUILT_IN) integer(1) else null,
                ),
            )
            assertEquals(name, CaptureAdmission.valueOf(value[8]), admission)
        }
    }
    @Test
    fun startup_and_route_transition_batches_are_discarded() {
        val expected = cases.getValue("startupAndTransition").split("|").map(CaptureBatchDecision::valueOf)
        val format = format("expectedClientFormat")
        val verified = CaptureRecordingSnapshot(device("verifiedScoDevice"), format, format, false)
        val verifier = CaptureAdmissionVerifier(PlatformCaptureInputKindVerifier(), CaptureInputKind.BLUETOOTH_SCO, device("verifiedScoDevice").id, format)
        val gate = CaptureBatchGate(verifier)
        val stable = CaptureReadTicket(1, verified)
        val actual = listOf(
            gate.finish(stable, 1, verified),
            gate.finish(stable, 1, verified),
            gate.finish(stable, 2, verified),
            gate.finish(CaptureReadTicket(2, verified), 2, verified),
            gate.finish(CaptureReadTicket(2, verified), 2, verified),
        )
        assertEquals(expected, actual)
    }

    @Test
    fun missing_route_waits_until_the_requested_sco_input_is_observed() {
        val format = format("expectedClientFormat")
        val verifier = CaptureAdmissionVerifier(PlatformCaptureInputKindVerifier(), CaptureInputKind.BLUETOOTH_SCO, device("verifiedScoDevice").id, format)
        val snapshot = CaptureRecordingSnapshot(null, format, format, false)
        val expected = cases.getValue("nullThenReady").split("|").map(CaptureAdmission::valueOf)
        assertEquals(expected, listOf(verifier.assess(snapshot), verifier.assess(snapshot.copy(input = device("verifiedScoDevice")))))
    }

    @Test
    fun bounded_readiness_waits_for_delayed_sco_and_fails_null_wrong_or_bad_format() {
        val expectedFormat = format("expectedClientFormat")
        val verifier = CaptureAdmissionVerifier(PlatformCaptureInputKindVerifier(), CaptureInputKind.BLUETOOTH_SCO, device("verifiedScoDevice").id, expectedFormat)
        listOf("readinessDelayed", "readinessNull", "readinessWrong", "readinessFormatError").forEach { name ->
            val parts = cases.getValue(name).split("|")
            val events = parts[0].split(",")
            var index = 0
            var now = 0L
            val timing = cases.getValue("readinessTiming").split("|").map(String::toLong)
            val readiness = CaptureReadiness(verifier, CaptureInputKind.BLUETOOTH_SCO, timing[0], timing[1]) { now }
            val actual = readiness.await(
                { true },
                {
                    val event = events[minOf(index, events.lastIndex)]
                    val input = when (event) {
                        "null" -> null
                        "wrong" -> device("wrongScoDevice")
                        else -> device("verifiedScoDevice")
                    }
                    val client = if (event == "badFormat") format("invalidClientFormat") else expectedFormat
                    CaptureRecordingSnapshot(input, client, expectedFormat, false)
                },
                { delay -> now += delay; index++ },
            )
            assertEquals(name, CaptureAdmission.valueOf(parts[1]), actual)
        }
    }

    @Test
    fun callback_before_admission_discards_a_previously_stable_read() {
        assertEquals("discarded", cases.getValue("transitionBeforeAdmission"))
        val expectedFormat = format("expectedClientFormat")
        val snapshot = CaptureRecordingSnapshot(device("verifiedScoDevice"), expectedFormat, expectedFormat, false)
        val barrier = CaptureRevisionBarrier()
        val revision = barrier.revision()
        barrier.changed()
        var submitted = false
        val result = barrier.submitIfStable(revision, snapshot, { snapshot }) { submitted = true; true }
        assertEquals(null, result)
        assertEquals(false, submitted)
        assertEquals(true, barrier.submitIfStable(barrier.revision(), snapshot, { snapshot }) { submitted = true; true })
        assertEquals(true, submitted)
    }

    @Test
    fun older_android_keeps_wake_unverified_and_does_not_verify_sco_silencing() {
        val client = format("expectedClientFormat")
        val snapshot = CaptureRecordingSnapshot(device("verifiedScoDevice"), client, null, null, silencingObservable = false)
        val wake = CaptureAdmissionVerifier(PlatformCaptureInputKindVerifier(), CaptureInputKind.BUILT_IN, null, client)
        val sco = CaptureAdmissionVerifier(PlatformCaptureInputKindVerifier(), CaptureInputKind.BLUETOOTH_SCO, device("verifiedScoDevice").id, client)
        assertEquals(CaptureAdmission.valueOf(cases.getValue("pre29Wake")), wake.assess(snapshot.copy(input = CaptureInputDevice(2, 15), selectedBuiltInDeviceId = 2)))
        assertEquals(CaptureAdmission.valueOf(cases.getValue("pre29Sco")), sco.assess(snapshot))
    }

    @Test
    fun built_in_metrics_label_input_as_unverified() {
        assertEquals(
            mapOf("inputKindVerification" to cases.getValue("wakeMetadataVerification")),
            captureRouteMetadata(null, InputKindVerification.UNVERIFIABLE),
        )
        assertEquals(mapOf("inputKindVerification" to "verified"), captureRouteMetadata(null, InputKindVerification.VERIFIED))
    }

}
