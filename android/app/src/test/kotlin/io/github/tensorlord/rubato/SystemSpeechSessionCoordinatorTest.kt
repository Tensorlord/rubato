package io.github.tensorlord.rubato

import org.junit.Assert.*
import org.junit.Test

class SystemSpeechSessionCoordinatorTest {
    private class Client : SpeechClient {
        lateinit var callback: (String?) -> Unit
        val calls = mutableListOf<String>()
        override fun start(onFinal: (String?) -> Unit) { calls.add("start"); callback = onFinal }
        override fun cancel() { calls.add("cancel") }
        override fun destroy() { calls.add("destroy") }
    }

    @Test fun cancelWaitsForMainQueueAndSuppressesLateCallbacks() {
        val queue = ArrayDeque<() -> Unit>()
        val client = Client()
        val coordinator = SystemSpeechSessionCoordinator({ queue.add(it) }, { _, _ -> client })
        val outcomes = mutableListOf<String?>()
        var acknowledged = false
        coordinator.start(1, 3000) { text, error -> assertNull(error); outcomes.add(text) }
        assertTrue(client.calls.isEmpty())
        queue.removeFirst().invoke()
        coordinator.cancel(1) { error -> assertNull(error); acknowledged = true }
        assertFalse(acknowledged)
        queue.removeFirst().invoke()
        assertEquals(listOf("start", "cancel", "destroy"), client.calls)
        assertTrue(acknowledged)
        client.callback("late result")
        queue.removeFirst().invoke()
        coordinator.cancel(1) { error -> assertNull(error) }
        queue.removeFirst().invoke()
        assertEquals(listOf(null), outcomes)
        assertEquals(listOf("start", "cancel", "destroy"), client.calls)
    }

    @Test fun normalCompletionDestroysBeforeDeliveringAndIgnoresOldSession() {
        val queue = ArrayDeque<() -> Unit>()
        val clients = mutableListOf<Client>()
        val coordinator = SystemSpeechSessionCoordinator({ queue.add(it) }, { _, _ -> Client().also(clients::add) })
        val outcomes = mutableListOf<String?>()
        coordinator.start(1, 3000) { text, error ->
            assertNull(error)
            assertEquals(listOf("start", "destroy"), clients.first().calls)
            outcomes.add(text)
        }
        queue.removeFirst().invoke()
        clients.first().callback("next track")
        queue.removeFirst().invoke()
        coordinator.start(2, 3000) { text, _ -> outcomes.add(text) }
        queue.removeFirst().invoke()
        clients.first().callback("late result")
        queue.removeFirst().invoke()
        assertEquals(listOf("next track"), outcomes)
        assertEquals(listOf("start"), clients.last().calls)
    }
}
