package io.github.tensorlord.rubato

import android.content.ContextWrapper
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.CompletableFuture
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * The production wake gate wiring: [OpenWakeWordChannelRuntime] built without `routeWakeGate` takes its gate from
 * [CommandRouteSessions.wakeGate], which asks the installed `wakeGateOpener` (the PCM channel installs it in `register`).
 * Tests that inject `routeWakeGate` never reach this path, so a regression to "the already open session only" passes them.
 */
class OpenWakeWordWakeGateWiringTest {
    private class Handle : OpenWakeWordAudioCaptureHandle {
        override val readerExitedAndReleased = CompletableFuture<Unit>()
        override val inputKindVerification = InputKindVerification.VERIFIED
        override fun start() = true
        override fun stop() { readerExitedAndReleased.complete(Unit) }
    }

    private class DeniedGate : CommandRouteWakeGate {
        var refusals = 0
        override fun wakeAdmission() = WakeAdmission.DENIED
        override fun wakeStartRefused() { refusals++ }
        override fun wakeReaderStarted(verification: InputKindVerification, stop: () -> Unit) = Unit
        override fun wakeReaderExited() = Unit
    }

    private class RecordingResult : MethodChannel.Result {
        val errors = mutableListOf<String>()
        override fun success(result: Any?) = Unit
        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) { errors += errorCode }
        override fun notImplemented() = Unit
    }

    @After
    fun resetProcessWideOpener() {
        CommandRouteSessions.wakeGateOpener = null
    }

    @Test
    fun a_wake_start_is_gated_by_the_session_the_installed_opener_returns() {
        val gate = DeniedGate()
        var opened = 0
        CommandRouteSessions.wakeGateOpener = { opened++; gate }
        var captureStarts = 0
        // No routeWakeGate argument: the runtime's own default gate is the object under test.
        val runtime = OpenWakeWordChannelRuntime(
            ContextWrapper(null),
            captureDeadlinesOverride = captureTestDeadlines(),
            platformDispatcher = OpenWakeWordPlatformDispatcher({ true }, { it.invoke() }),
            workerPost = { it.run(); true },
            initiallyInitialized = true,
            nativeCaptureFactoryOverride = { _, _, _, _, _ -> captureStarts++; Handle() },
            callerProvider = { CaptureChannelCaller.PRODUCTION_SERVICE },
        )
        val result = RecordingResult()

        runtime.startCapture(mapOf("dartClockUs" to 1L, "captureMode" to "native"), result)

        assertEquals(listOf(OpenWakeWordError.WAKE_NOT_ADMITTED), result.errors)
        assertEquals(1, opened)
        assertEquals(1, gate.refusals)
        assertEquals(0, captureStarts)
    }
}
