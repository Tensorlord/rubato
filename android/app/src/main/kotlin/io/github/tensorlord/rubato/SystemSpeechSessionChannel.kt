package io.github.tensorlord.rubato

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

internal interface SpeechClient {
    fun start(onFinal: (String?) -> Unit)
    fun cancel()
    fun destroy()
}

/** All state and client operations execute on the supplied main-thread queue. */
internal class SystemSpeechSessionCoordinator(
    private val post: (() -> Unit) -> Unit,
    private val create: (Long, Long) -> SpeechClient,
) {
    private class Session(val id: Long, val client: SpeechClient, val result: (String?, Throwable?) -> Unit)
    private var active: Session? = null

    fun start(id: Long, pauseMillis: Long, result: (String?, Throwable?) -> Unit) = post {
        if (active != null) {
            result(null, IllegalStateException("recognizer busy"))
            return@post
        }
        var session: Session? = null
        try {
            val client = create(id, pauseMillis)
            session = Session(id, client, result)
            active = session
            val current = session
            client.start { text -> post { finish(current, text) } }
        } catch (error: Exception) {
            active = null
            try { session?.client?.destroy() } catch (_: Exception) { }
            result(null, error)
        }
    }

    private fun finish(session: Session, text: String?) {
        if (active !== session) return
        active = null
        try {
            session.client.destroy()
            session.result(text, null)
        } catch (error: Exception) {
            session.result(null, error)
        }
    }

    fun cancel(id: Long, done: (Throwable?) -> Unit) = post {
        val session = active
        if (session == null || session.id != id) {
            done(null)
            return@post
        }
        active = null
        var failure: Exception? = null
        try { session.client.cancel() } catch (error: Exception) { failure = error }
        try { session.client.destroy() } catch (error: Exception) { if (failure == null) failure = error }
        session.result(null, failure)
        done(failure)
    }
}

internal object SystemSpeechSessionChannel {
    const val CHANNEL_NAME = "rubato/system_speech"

    fun register(messenger: BinaryMessenger, context: Context) {
        val handler = Handler(Looper.getMainLooper())
        val coordinator = SystemSpeechSessionCoordinator(
            post = { operation -> handler.post(operation) },
            create = { _, pause -> AndroidSpeechClient(context, pause) },
        )
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            val id = call.argument<Number>("id")?.toLong()
            if (id == null) {
                result.error("arguments", "missing session id", null)
            } else when (call.method) {
                "recognize" -> coordinator.start(id, call.argument<Number>("pauseMillis")?.toLong() ?: 0) { text, error ->
                    if (error == null) result.success(text) else result.error("recognizer", "recognizer failed", null)
                }
                "cancel" -> coordinator.cancel(id) { error ->
                    if (error == null) result.success(null) else result.error("cleanup", "recognizer cleanup failed", null)
                }
                else -> result.notImplemented()
            }
        }
    }
}

private class AndroidSpeechClient(context: Context, private val pauseMillis: Long) : SpeechClient {
    private val recognizer = SpeechRecognizer.createSpeechRecognizer(context)

    override fun start(onFinal: (String?) -> Unit) {
        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onError(error: Int) = onFinal(null)
            override fun onResults(results: Bundle?) = onFinal(
                results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull(),
            )
            override fun onPartialResults(partialResults: Bundle?) {}
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, pauseMillis)
        }
        recognizer.startListening(intent)
    }

    override fun cancel() = recognizer.cancel()
    override fun destroy() = recognizer.destroy()
}
