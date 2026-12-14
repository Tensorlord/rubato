package io.github.tensorlord.rubato

import android.media.AudioDeviceInfo
import android.content.ContextWrapper
import io.flutter.plugin.common.MethodChannel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OpenWakeWordRouteSelectionTest {
    private fun device(
        id: Int,
        type: Int = AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
        rates: IntArray = intArrayOf(16_000),
    ) = OpenWakeWordRouteDevice(id, type, rates)

    @Test
    fun selects_one_current_sco_and_allows_empty_advertised_rates() {
        val selected = OpenWakeWordRouteSelector.select(
            OpenWakeWordInputRouteRequest("bluetoothSco", null, 16_000),
            listOf(device(42, rates = intArrayOf())),
        )

        assertEquals(42, selected.device.id)
        assertEquals(16_000, selected.sampleRate)
    }

    @Test
    fun rejects_missing_ambiguous_stale_wrong_and_unsupported_routes() {
        val cases = listOf(
            OpenWakeWordInputRouteRequest("bluetoothSco", null, 16_000) to emptyList(),
            OpenWakeWordInputRouteRequest("bluetoothSco", null, 16_000) to listOf(device(1), device(2)),
            OpenWakeWordInputRouteRequest("bluetoothSco", 99, 16_000) to listOf(device(1)),
            OpenWakeWordInputRouteRequest("bluetoothSco", 1, 16_000) to listOf(device(1, AudioDeviceInfo.TYPE_BUILTIN_MIC)),
            OpenWakeWordInputRouteRequest("bluetoothSco", null, 8_000) to listOf(device(1)),
            OpenWakeWordInputRouteRequest("bluetoothSco", null, 16_000) to listOf(device(1, rates = intArrayOf(8_000))),
        )

        cases.forEach { (request, devices) ->
            try {
                OpenWakeWordRouteSelector.select(request, devices)
                throw AssertionError("route should be unavailable: $request")
            } catch (error: OpenWakeWordRouteFailure) {
                assertEquals("OWW_ROUTE_UNAVAILABLE", error.code)
                assertTrue(error.message.isNotBlank())
            }
        }
    }

    @Test
    fun duplicate_device_id_is_not_treated_as_a_current_route() {
        try {
            OpenWakeWordRouteSelector.select(
                OpenWakeWordInputRouteRequest("bluetoothSco", 7, 16_000),
                listOf(device(7), device(7)),
            )
            throw AssertionError("duplicate route ID should be rejected")
        } catch (error: OpenWakeWordRouteFailure) {
            assertEquals("OWW_ROUTE_UNAVAILABLE", error.code)
        }
    }

    @Test
    fun runtime_passes_the_current_route_to_the_native_capture_factory() {
        var selectedId: Int? = null
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher(
                isMainThread = { true },
                postToMain = { it.invoke() },
            ),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            inputDevicesProviderOverride = { listOf(device(42, rates = intArrayOf())) },
            routedCaptureFactoryOverride = { _, _, route, _, _, _ ->
                selectedId = route.device.id
                object : OpenWakeWordAudioCaptureHandle {
                    override val readerExitedAndReleased = java.util.concurrent.CompletableFuture<Unit>()
                    override val inputKindVerification = InputKindVerification.VERIFIED
                    override fun start() = true
                    override fun stop() { readerExitedAndReleased.complete(Unit) }
                }
            },
        )
        val start = RecordingResult()
        runtime.startCapture(
            mapOf(
                "dartClockUs" to 1L,
                "captureMode" to "native",
                "inputRoute" to mapOf(
                    "kind" to "bluetoothSco",
                    "sampleRate" to 16_000,
                ),
            ),
            start,
        )
        assertEquals(1, start.successes)
        assertEquals(42, selectedId)

        runtime.stopCapture(RecordingResult())
    }

    @Test
    fun runtime_refuses_a_strict_sco_capture_that_only_claims_start_success() {
        val row = javaClass.getResourceAsStream("/capture_input_cases.yaml")!!.bufferedReader().readLines()
            .single { it.startsWith("strictUnverifiedRuntime:") }.substringAfter(":").trim().split("|")
        val routeId = row[2].toInt()
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            inputDevicesProviderOverride = { listOf(device(routeId)) },
            routedCaptureFactoryOverride = { _, _, _, _, _, _ ->
                object : OpenWakeWordAudioCaptureHandle {
                    override val readerExitedAndReleased = java.util.concurrent.CompletableFuture<Unit>()
                    override val inputKindVerification = InputKindVerification.UNVERIFIABLE
                    override fun start() = true
                    override fun stop() { readerExitedAndReleased.complete(Unit) }
                }
            },
        )
        val result = RecordingResult()
        runtime.startCapture(
            mapOf("dartClockUs" to 1L, "captureMode" to "native",
                "inputRoute" to mapOf("kind" to row[0], "sampleRate" to row[1].toInt())),
            result,
        )
        assertEquals(row[3], result.errors.single().first)
        val frame = RecordingResult()
        runtime.claimFrameFedCapture(frame)
        assertEquals(1, frame.successes)
    }

    @Test
    fun runtime_surfaces_route_selection_failure_and_releases_source() {
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher(
                isMainThread = { true },
                postToMain = { it.invoke() },
            ),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            inputDevicesProviderOverride = { listOf(device(42)) },
            routedCaptureFactoryOverride = { _, _, _, _, _, _ ->
                object : OpenWakeWordAudioCaptureHandle {
                    override val startFailure = OpenWakeWordCaptureStartFailure(
                        "OWW_ROUTE_SELECTION",
                        "preferred device was rejected",
                    )

                    override val readerExitedAndReleased = java.util.concurrent.CompletableFuture<Unit>()
                    override fun start(): Boolean { readerExitedAndReleased.complete(Unit); return false }
                    override fun stop() { readerExitedAndReleased.complete(Unit) }
                }
            },
        )
        val result = RecordingResult()
        runtime.startCapture(
            mapOf(
                "dartClockUs" to 1L,
                "captureMode" to "native",
                "inputRoute" to mapOf("kind" to "bluetoothSco", "sampleRate" to 16_000),
            ),
            result,
        )

        assertEquals(1, result.errors.size)
        assertEquals("OWW_ROUTE_SELECTION", result.errors.single().first)

        // A failed native activation must release the shared source lease;
        // otherwise the next frame-fed start would be spuriously blocked.
        val frameFedClaim = RecordingResult()
        runtime.claimFrameFedCapture(frameFedClaim)
        assertEquals(1, frameFedClaim.successes)
    }

    private class RecordingResult : MethodChannel.Result {
        val errors = mutableListOf<Pair<String, String?>>()
        var successes = 0
        var value: Map<String, Any?>? = null

        override fun success(result: Any?) {
            successes++
            @Suppress("UNCHECKED_CAST")
            value = result as? Map<String, Any?>
        }

        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
            errors += errorCode to errorMessage
        }
        override fun notImplemented() = Unit
    }
}
