package io.github.tensorlord.rubato

import android.content.ContextWrapper
import android.media.AudioDeviceInfo
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.CompletableFuture
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The native wake channel's evaluation fence and its consultation of the command route. */
class CaptureRouteGateTest {
    private val scoRequest = mapOf(
        "dartClockUs" to 1L,
        "captureMode" to "native",
        "inputRoute" to mapOf("kind" to "bluetoothSco", "sampleRate" to 16_000),
    )
    private val builtInRequest = mapOf("dartClockUs" to 1L, "captureMode" to "native")

    private class Handle(override val inputKindVerification: InputKindVerification?) : OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = CompletableFuture<Unit>()
        override fun start() = true
        override fun stop() { readerExitedAndReleased.complete(Unit) }
    }

    private class Gate(private val admission: WakeAdmission) : CommandRouteWakeGate {
        val started = mutableListOf<InputKindVerification>()
        var exits = 0
        var refusals = 0
        override fun wakeAdmission() = admission
        override fun wakeStartRefused() { refusals++ }
        override fun wakeReaderStarted(verification: InputKindVerification, stop: () -> Unit) { started += verification }
        override fun wakeReaderExited() { exits++ }
    }

    private class Factories {
        var routedStarts = 0
        var builtInStarts = 0
        val handles = mutableListOf<Handle>()
    }

    private fun runtime(
        caller: CaptureChannelCaller,
        gate: CommandRouteWakeGate? = null,
        builtInVerification: InputKindVerification? = InputKindVerification.VERIFIED,
        factories: Factories = Factories(),
    ) = OpenWakeWordChannelRuntime(
        ContextWrapper(null),
        captureDeadlinesOverride = captureTestDeadlines(),
        platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
        workerPost = { it.run(); true },
        initiallyInitialized = true,
        inputDevicesProviderOverride = {
            listOf(OpenWakeWordRouteDevice(42, AudioDeviceInfo.TYPE_BLUETOOTH_SCO, intArrayOf(16_000)))
        },
        routedCaptureFactoryOverride = { _, _, _, _, _, _ ->
            factories.routedStarts++
            Handle(InputKindVerification.VERIFIED).also { factories.handles += it }
        },
        nativeCaptureFactoryOverride = { _, _, _, _, _ ->
            factories.builtInStarts++
            Handle(builtInVerification).also { factories.handles += it }
        },
        callerProvider = { caller },
        routeWakeGate = { gate },
    )

    @Test
    fun the_production_service_cannot_start_the_strict_evaluation_route() {
        val factories = Factories()
        val runtime = runtime(CaptureChannelCaller.PRODUCTION_SERVICE, factories = factories)
        val result = RecordingResult()
        runtime.startCapture(scoRequest, result)
        assertEquals(listOf(OpenWakeWordError.ROUTE_UNAVAILABLE), result.errors)
        assertEquals(0, factories.routedStarts)
        val frame = RecordingResult()
        runtime.claimFrameFedCapture(frame)
        assertEquals(1, frame.successes)
    }

    @Test
    fun the_production_service_cannot_run_the_route_probe() {
        val runtime = runtime(CaptureChannelCaller.PRODUCTION_SERVICE)
        val result = RecordingResult()
        runtime.runRouteProbe(mapOf<String, Any?>(), result)
        assertEquals(listOf(OpenWakeWordError.ROUTE_UNAVAILABLE), result.errors)
        val frame = RecordingResult()
        runtime.claimFrameFedCapture(frame)
        assertEquals(1, frame.successes)
    }

    /** Regression: the strict evaluator keeps working for the activity, and the wake gate is not consulted. */
    @Test
    fun the_activity_keeps_the_strict_evaluation_route() {
        val factories = Factories()
        val gate = Gate(WakeAdmission.DENIED)
        val runtime = runtime(CaptureChannelCaller.ACTIVITY, gate, factories = factories)
        val result = RecordingResult()
        runtime.startCapture(scoRequest, result)
        assertEquals(1, result.successes)
        assertEquals(1, factories.routedStarts)
        assertTrue(gate.started.isEmpty())
        runtime.stopCapture(RecordingResult())
    }

    /** The production caller rule, unmodified: the service flag decides on every call, not at registration. */
    private fun defaultCallerRuntime() = OpenWakeWordChannelRuntime(
        ContextWrapper(null),
        captureDeadlinesOverride = captureTestDeadlines(),
        platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
        workerPost = { it.run(); true },
        initiallyInitialized = true,
        inputDevicesProviderOverride = {
            listOf(OpenWakeWordRouteDevice(42, AudioDeviceInfo.TYPE_BLUETOOTH_SCO, intArrayOf(16_000)))
        },
        routedCaptureFactoryOverride = { _, _, _, _, _, _ -> Handle(InputKindVerification.VERIFIED) },
        nativeCaptureFactoryOverride = { _, _, _, _, _ -> Handle(InputKindVerification.VERIFIED) },
        routeWakeGate = { null },
    )

    /** The flag has a private setter; the test stands in for the service entering and leaving the foreground. */
    private fun setServiceRunning(running: Boolean) {
        VoiceForegroundService::class.java.getDeclaredField("isRunning").apply { isAccessible = true }
            .setBoolean(null, running)
    }

    @Test
    fun the_evaluation_fence_follows_the_service_state_whichever_engine_owner_started_first() {
        try {
            // Activity-first: the runtime exists before the service enters the foreground.
            setServiceRunning(false)
            val runtime = defaultCallerRuntime()
            val admitted = RecordingResult()
            runtime.startCapture(scoRequest, admitted)
            assertEquals(1, admitted.successes)
            runtime.stopCapture(RecordingResult())

            setServiceRunning(true)
            val refused = RecordingResult()
            runtime.startCapture(scoRequest, refused)
            assertEquals(listOf(OpenWakeWordError.ROUTE_UNAVAILABLE), refused.errors)
            val probe = RecordingResult()
            runtime.runRouteProbe(mapOf<String, Any?>(), probe)
            assertEquals(listOf(OpenWakeWordError.ROUTE_UNAVAILABLE), probe.errors)

            // Service-first: a runtime created while the service runs is fenced from its first call, and the
            // fence lifts when the service stops (a visible Activity is fenced too while the service
            // runs).
            val serviceFirst = defaultCallerRuntime()
            val first = RecordingResult()
            serviceFirst.startCapture(scoRequest, first)
            assertEquals(listOf(OpenWakeWordError.ROUTE_UNAVAILABLE), first.errors)
            setServiceRunning(false)
            val later = RecordingResult()
            serviceFirst.startCapture(scoRequest, later)
            assertEquals(1, later.successes)
            serviceFirst.stopCapture(RecordingResult())
        } finally {
            setServiceRunning(false)
        }
    }

    @Test
    fun built_in_wake_is_refused_while_the_command_route_denies_it() {
        val factories = Factories()
        val result = RecordingResult()
        val gate = Gate(WakeAdmission.DENIED)
        runtime(CaptureChannelCaller.PRODUCTION_SERVICE, gate, factories = factories)
            .startCapture(builtInRequest, result)
        assertEquals(listOf(OpenWakeWordError.WAKE_NOT_ADMITTED), result.errors)
        assertEquals(0, factories.builtInStarts)
        // The route learns that wake is wanted, so its next admission edge offers the re-arm.
        assertEquals(1, gate.refusals)
    }

    @Test
    fun wake_after_the_rearm_deadline_requires_a_verified_built_in_recorder() {
        for (verification in listOf(InputKindVerification.UNVERIFIABLE, InputKindVerification.MISMATCH, null)) {
            val gate = Gate(WakeAdmission.VERIFIED_BUILT_IN_ONLY)
            val result = RecordingResult()
            runtime(CaptureChannelCaller.PRODUCTION_SERVICE, gate, verification).startCapture(builtInRequest, result)
            assertEquals(verification.toString(), listOf(OpenWakeWordError.ROUTE_SELECTION), result.errors)
            assertTrue(gate.started.isEmpty())
        }
        val gate = Gate(WakeAdmission.VERIFIED_BUILT_IN_ONLY)
        val result = RecordingResult()
        runtime(CaptureChannelCaller.PRODUCTION_SERVICE, gate, InputKindVerification.VERIFIED).startCapture(builtInRequest, result)
        assertEquals(1, result.successes)
        assertEquals(listOf(InputKindVerification.VERIFIED), gate.started)
    }

    @Test
    fun an_admitted_wake_reader_reports_its_start_and_its_release_to_the_route() {
        val factories = Factories()
        val gate = Gate(WakeAdmission.ALLOWED)
        val runtime = runtime(CaptureChannelCaller.PRODUCTION_SERVICE, gate, factories = factories)
        val result = RecordingResult()
        runtime.startCapture(builtInRequest, result)
        assertEquals(1, result.successes)
        assertEquals(listOf(InputKindVerification.VERIFIED), gate.started)
        assertEquals(0, gate.exits)
        runtime.stopCapture(RecordingResult())
        factories.handles.single().readerExitedAndReleased.complete(Unit)
        assertEquals(1, gate.exits)
    }

    private class RecordingResult : MethodChannel.Result {
        val errors = mutableListOf<String>()
        var successes = 0
        override fun success(result: Any?) { successes++ }
        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) { errors += errorCode }
        override fun notImplemented() = Unit
    }
}
