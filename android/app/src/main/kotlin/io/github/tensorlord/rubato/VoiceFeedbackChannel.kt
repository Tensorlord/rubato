package io.github.tensorlord.rubato

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.SoundPool
import android.os.Build
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.Locale
import java.util.UUID

internal enum class VoiceCue { CAPTURE_READY, OUTCOME }

internal interface SpeechEngine {
    fun whenReady(callback: (Result<Unit>) -> Unit)
    fun speak(text: String, utteranceId: String, callback: (Result<Unit>) -> Unit): Boolean
    fun stop()
}

internal interface SpeechAudioFocus {
    fun request(): Boolean
    fun abandon()
}

internal interface VoiceCuePlayer {
    fun play(cue: VoiceCue): Boolean
}

/** Why transient may-duck focus is held; one focus request serves all owners. */
internal enum class FocusOwner { SPEECH, PLAYBACK_DUCKING }

/**
 * Owns the transient focus lifetime of speech and of playback ducking during a
 * capture. Focus is requested when the first owner arrives and abandoned when
 * the last one leaves, so a spoken question followed by its answer capture
 * keeps other apps ducked without a gap. Cues never pass through this class.
 */
internal class VoiceFeedbackCoordinator(
    private val speech: SpeechEngine,
    private val focus: SpeechAudioFocus,
    private val cues: VoiceCuePlayer,
) {
    private data class ActiveSpeech(
        val id: String,
        val completion: (Result<Unit>) -> Unit,
    )

    private var active: ActiveSpeech? = null
    private val focusOwners = mutableSetOf<FocusOwner>()

    @Synchronized
    fun speak(text: String, completion: (Result<Unit>) -> Unit) {
        if (active != null) cancel()
        if (text.isBlank()) {
            completion(Result.failure(IllegalArgumentException("Speech text is blank")))
            return
        }
        val utterance = ActiveSpeech(UUID.randomUUID().toString(), completion)
        active = utterance
        try {
            speech.whenReady { ready -> startSpeaking(utterance, text, ready) }
        } catch (error: Throwable) {
            finish(utterance.id, Result.failure(error))
        }
    }

    @Synchronized
    fun cancel() {
        val utterance = active ?: return
        active = null
        try {
            speech.stop()
        } finally {
            releaseFocus(FocusOwner.SPEECH)
            utterance.completion(Result.failure(SpeechCancelledException()))
        }
    }

    /**
     * Ducks other apps' playback until [restorePlayback]. Returns false when
     * focus is not granted; the capture goes on either way. Idempotent.
     */
    @Synchronized
    fun duckPlayback(): Boolean = acquireFocus(FocusOwner.PLAYBACK_DUCKING)

    /** Ends [duckPlayback]; a no-op when it is not held. */
    @Synchronized
    fun restorePlayback() = releaseFocus(FocusOwner.PLAYBACK_DUCKING)

    fun play(cue: VoiceCue): Boolean = runCatching { cues.play(cue) }.getOrDefault(false)

    @Synchronized
    private fun finish(id: String, outcome: Result<Unit>) {
        val utterance = active?.takeIf { it.id == id } ?: return
        active = null
        releaseFocus(FocusOwner.SPEECH)
        utterance.completion(outcome)
    }

    @Synchronized
    private fun startSpeaking(utterance: ActiveSpeech, text: String, ready: Result<Unit>) {
        if (active?.id != utterance.id) return
        if (ready.isFailure) {
            finish(utterance.id, ready)
            return
        }
        if (!acquireFocus(FocusOwner.SPEECH)) {
            finish(
                utterance.id,
                Result.failure(IllegalStateException("Audio focus unavailable")),
            )
            return
        }
        try {
            val accepted = speech.speak(text, utterance.id) { outcome ->
                finish(utterance.id, outcome)
            }
            if (!accepted) finish(
                utterance.id,
                Result.failure(IllegalStateException("Speech engine rejected utterance")),
            )
        } catch (error: Throwable) {
            finish(utterance.id, Result.failure(error))
        }
    }

    private fun acquireFocus(owner: FocusOwner): Boolean {
        if (owner in focusOwners) return true
        if (focusOwners.isEmpty() && !runCatching { focus.request() }.getOrDefault(false)) {
            return false
        }
        focusOwners.add(owner)
        return true
    }

    private fun releaseFocus(owner: FocusOwner) {
        if (!focusOwners.remove(owner)) return
        if (focusOwners.isEmpty()) runCatching { focus.abandon() }
    }
}

internal class SpeechCancelledException : Exception("Speech cancelled")

internal class AndroidSpeechEngine(context: Context) : SpeechEngine {
    private val tts = TextToSpeech(context.applicationContext) { status ->
        initialized = status == TextToSpeech.SUCCESS
        initializationComplete = true
        val waiting = readinessCallbacks.toList()
        readinessCallbacks.clear()
        val result = if (initialized) Result.success(Unit) else Result.failure(
            IllegalStateException("TextToSpeech initialization failed"),
        )
        waiting.forEach { it(result) }
    }
    private var initialized = false
    private var initializationComplete = false
    private val readinessCallbacks = mutableListOf<(Result<Unit>) -> Unit>()

    init {
        tts.setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
        )
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String) = Unit
            override fun onDone(utteranceId: String) {
                callbacks.remove(utteranceId)?.invoke(Result.success(Unit))
            }
            @Deprecated("Deprecated by Android")
            override fun onError(utteranceId: String) {
                reportError(utteranceId)
            }
            override fun onError(utteranceId: String, errorCode: Int) {
                reportError(utteranceId)
            }
        })
        tts.language = Locale.getDefault()
    }

    private val callbacks = mutableMapOf<String, (Result<Unit>) -> Unit>()

    override fun whenReady(callback: (Result<Unit>) -> Unit) {
        if (!initializationComplete) {
            readinessCallbacks.add(callback)
            return
        }
        callback(
            if (initialized) Result.success(Unit) else Result.failure(
                IllegalStateException("TextToSpeech initialization failed"),
            ),
        )
    }

    private fun reportError(utteranceId: String) {
        callbacks.remove(utteranceId)?.invoke(
            Result.failure(IllegalStateException("Speech playback failed")),
        )
    }

    override fun speak(
        text: String,
        utteranceId: String,
        callback: (Result<Unit>) -> Unit,
    ): Boolean {
        return performSpeak(text, utteranceId, callback)
    }

    private fun performSpeak(
        text: String,
        utteranceId: String,
        callback: (Result<Unit>) -> Unit,
    ): Boolean {
        if (!initialized) {
            callback(Result.failure(IllegalStateException("TextToSpeech initialization failed")))
            return false
        }
        callbacks[utteranceId] = callback
        val result = tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        if (result == TextToSpeech.ERROR) callbacks.remove(utteranceId)
        return result != TextToSpeech.ERROR
    }

    override fun stop() {
        tts.stop()
        callbacks.clear()
    }
}

internal class AndroidSpeechAudioFocus(context: Context) : SpeechAudioFocus {
    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val focusListener = AudioManager.OnAudioFocusChangeListener { }
    private val request = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setOnAudioFocusChangeListener(focusListener)
            .build()
    } else null

    override fun request(): Boolean = if (request != null) {
        audioManager.requestAudioFocus(request) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
    } else {
        @Suppress("DEPRECATION")
        audioManager.requestAudioFocus(
            focusListener,
            AudioManager.STREAM_MUSIC,
            AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK,
        ) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
    }

    override fun abandon() {
        if (request != null) {
            audioManager.abandonAudioFocusRequest(request)
        } else {
            @Suppress("DEPRECATION")
            audioManager.abandonAudioFocus(focusListener)
        }
    }
}

internal class AndroidVoiceCuePlayer(context: Context) : VoiceCuePlayer {
    private val soundPool: SoundPool
    private val sounds = mutableMapOf<VoiceCue, Int>()
    private val loaded = mutableSetOf<Int>()

    init {
        val attributes = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
        soundPool = SoundPool.Builder().setMaxStreams(1).setAudioAttributes(attributes).build()
        soundPool.setOnLoadCompleteListener { _, sampleId, status ->
            if (status == 0) loaded.add(sampleId)
        }
        sounds[VoiceCue.CAPTURE_READY] = soundPool.load(context, R.raw.capture_ready, 1)
        sounds[VoiceCue.OUTCOME] = soundPool.load(context, R.raw.outcome, 1)
    }

    override fun play(cue: VoiceCue): Boolean {
        val sound = sounds[cue] ?: return false
        if (sound !in loaded) return false
        return soundPool.play(sound, 1f, 1f, 1, 0, 1f) != 0
    }
}

class VoiceFeedbackChannel private constructor(
    private val coordinator: VoiceFeedbackCoordinator,
) {
    companion object {
        const val CHANNEL_NAME = "rubato/voice_feedback"

        /**
         * One coordinator per process. The Activity registers the channel each
         * time it attaches to the cached engine; a new coordinator per attach
         * would orphan the focus a capture holds while the Activity comes to
         * the front.
         */
        private var sharedCoordinator: VoiceFeedbackCoordinator? = null

        @Synchronized
        private fun coordinator(context: Context): VoiceFeedbackCoordinator =
            sharedCoordinator ?: VoiceFeedbackCoordinator(
                AndroidSpeechEngine(context),
                AndroidSpeechAudioFocus(context),
                AndroidVoiceCuePlayer(context),
            ).also { sharedCoordinator = it }

        fun register(messenger: io.flutter.plugin.common.BinaryMessenger, context: Context) {
            val coordinator = coordinator(context)
            val channel = MethodChannel(messenger, CHANNEL_NAME)
            val handler = VoiceFeedbackChannel(coordinator)
            channel.setMethodCallHandler(handler::handle)
        }
    }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "speak" -> {
                val text = call.argument<String>("text")
                if (text == null) {
                    result.error("invalid_text", "Speech text is required", null)
                    return
                }
                coordinator.speak(text) { outcome ->
                    outcome.fold(
                        onSuccess = { result.success(null) },
                        onFailure = { error ->
                            val code = if (error is SpeechCancelledException) "cancelled" else "speech_failed"
                            result.error(code, error.message, null)
                        },
                    )
                }
            }
            "cancel" -> {
                coordinator.cancel()
                result.success(null)
            }
            "duckPlayback" -> result.success(coordinator.duckPlayback())
            "restorePlayback" -> {
                coordinator.restorePlayback()
                result.success(null)
            }
            "playCaptureReady" -> result.success(coordinator.play(VoiceCue.CAPTURE_READY))
            "playOutcome" -> result.success(coordinator.play(VoiceCue.OUTCOME))
            else -> result.notImplemented()
        }
    }
}
