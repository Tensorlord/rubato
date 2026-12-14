package io.github.tensorlord.rubato

import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OpenWakeWordPlatformDispatcherTest {
    @Test
    fun worker_result_callbacks_are_queued_and_run_on_main_dispatcher() {
        val mainQueue = ConcurrentLinkedQueue<() -> Unit>()
        val callbackThread = AtomicReference<String?>()
        val result = RecordingResult(callbackThread)
        val dispatcher = dispatcher(mainQueue)

        thread(name = "openwakeword-eval") {
            dispatcher.resultSuccess(result, mapOf("sequence" to 7L))
            dispatcher.resultError(result, "OWW_INFERENCE", "inference failed", mapOf("step" to 3L))
            dispatcher.resultNotImplemented(result)
        }.join()

        assertEquals(3, mainQueue.size)
        assertTrue(result.calls.isEmpty())
        drainOnMain(mainQueue)
        assertEquals(
            listOf("success:{sequence=7}", "error:OWW_INFERENCE:inference failed:{step=3}", "notImplemented"),
            result.calls,
        )
        assertEquals("test-main", callbackThread.get())
    }

    @Test
    fun event_callbacks_use_production_router_and_cancelled_sink_is_suppressed() {
        val mainQueue = ConcurrentLinkedQueue<() -> Unit>()
        val dispatcher = dispatcher(mainQueue)
        val router = OpenWakeWordEventSinkRouter(dispatcher)
        val oldSink = RecordingEventSink()
        val oldRegistration = router.replace(oldSink)!!

        assertTrue(router.success(oldRegistration, mapOf("type" to "old")))
        assertTrue(router.error(oldRegistration, "OWW_INFERENCE", "old error", null))
        val newSink = RecordingEventSink()
        val newRegistration = router.replace(newSink)!!

        assertFalse(router.isActive(oldRegistration))
        assertFalse(router.success(oldRegistration, mapOf("type" to "stale")))
        assertTrue(router.success(newRegistration, mapOf("type" to "new")))
        assertTrue(router.error(newRegistration, "OWW_BACKPRESSURE", "new error", mapOf("queueDepth" to 8)))
        drainOnMain(mainQueue)

        assertTrue(oldSink.calls.isEmpty())
        assertEquals(
            listOf(
                "success:{type=new}",
                "error:OWW_BACKPRESSURE:new error:{queueDepth=8}",
            ),
            newSink.calls,
        )
    }

    @Test
    fun score_event_records_main_dispatch_delay_without_audio_metadata() {
        val mainQueue = ConcurrentLinkedQueue<() -> Unit>()
        val dispatcher = dispatcher(mainQueue)
        val router = OpenWakeWordEventSinkRouter(dispatcher)
        val sink = RecordingEventSink()
        val registration = router.replace(sink)!!

        assertTrue(
            router.success(
                registration,
                mapOf(
                    "type" to "score",
                    "nativeScoreUs" to 50L,
                    "score" to 0.25f,
                ),
            ),
        )
        drainOnMain(mainQueue)

        val event = sink.events.single()
        assertTrue((event["mainDispatchDelayMs"] as Double) >= 0.0)
        assertFalse(event.containsKey("pcm"))
    }

    private fun dispatcher(mainQueue: ConcurrentLinkedQueue<() -> Unit>) =
        OpenWakeWordPlatformDispatcher(
            isMainThread = { Thread.currentThread().name == "test-main" },
            postToMain = { callback -> mainQueue.add(callback) },
            monotonicUs = { 100L },
        )

    private fun drainOnMain(mainQueue: ConcurrentLinkedQueue<() -> Unit>) {
        thread(name = "test-main") {
            while (mainQueue.isNotEmpty()) mainQueue.remove().invoke()
        }.join()
    }

    private class RecordingResult(private val callbackThread: AtomicReference<String?>) : MethodChannel.Result {
        val calls = mutableListOf<String>()

        override fun success(result: Any?) {
            callbackThread.set(Thread.currentThread().name)
            calls.add("success:$result")
        }

        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
            callbackThread.set(Thread.currentThread().name)
            calls.add("error:$errorCode:$errorMessage:$errorDetails")
        }

        override fun notImplemented() {
            callbackThread.set(Thread.currentThread().name)
            calls.add("notImplemented")
        }
    }

    private class RecordingEventSink : EventChannel.EventSink {
        val calls = mutableListOf<String>()
        val events = mutableListOf<Map<*, *>>()

        override fun success(event: Any?) {
            if (event is Map<*, *>) events.add(event)
            calls.add("success:$event")
        }

        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
            calls.add("error:$errorCode:$errorMessage:$errorDetails")
        }

        override fun endOfStream() = Unit
    }
}
