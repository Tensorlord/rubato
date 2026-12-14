package io.github.tensorlord.rubato

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.view.WindowManager
import android.widget.TextView
import java.io.File
import java.io.IOException

/**
 * Debug-only (src/debug, declared in the debug manifest): runs the Android system
 * speech recognizer over recorded WAV files and writes a transcripts file in the
 * format of the bake-off scorer, so the recognizer can be scored next to the cloud
 * engines on the same audio. Started from the host with `am start`; see
 * `tool/system_recognizer_bake_off.ps1`.
 *
 * Reads the .wav files of `recognizer_input` (and `terms.txt` when biasing is on) and writes
 * `recognizer_output/` under the app's external files directory, which `adb push`
 * and `adb pull` reach without root. Each recording is fed to the recognizer as an
 * audio source (`RecognizerIntent.EXTRA_AUDIO_SOURCE`, API 33), one at a time;
 * partial results are requested only when the settings say so. With a segmented session
 * (`EXTRA_SEGMENTED_SESSION`) the text arrives per segment in `onSegmentResults`; every
 * callback of the recognizer is also written to `callbacks.jsonl` (see [CallbackLog]).
 */
class RecordedAudioRecognitionActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var view: TextView
    private lateinit var settings: RecognitionRunSettings
    private lateinit var inputDirectory: File
    private lateinit var outputDirectory: File
    private var recognizer: SpeechRecognizer? = null
    private var recordings: List<File> = emptyList()
    private var biasStrings = ArrayList<String>()
    private var next = 0
    private var running = false
    private var current: Utterance? = null

    /** State of the recording being recognized. */
    private class Utterance(
        val id: String,
        val audio: ByteArray,
        val startedAt: Long,
        val collector: RecognitionTextCollector,
    ) {
        @Volatile var bytesFed = 0L
        @Volatile var feedCompleted = false
        @Volatile var feedEndedAt: Long? = null
        var finished = false
        var detectedLanguage: String? = null
        var languageConfidence: Int? = null
        var source: ParcelFileDescriptor? = null
        var timeout: Runnable? = null
        var rmsCalls = 0
        var bufferCalls = 0
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        view = TextView(this).apply {
            textSize = 18f
            setPadding(32, 32, 32, 32)
        }
        setContentView(view)
        start()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        // One run at a time: a second start command while running is ignored.
    }

    override fun onDestroy() {
        main.removeCallbacksAndMessages(null)
        recognizer?.destroy()
        recognizer = null
        super.onDestroy()
    }

    private fun start() {
        if (running) return
        val base = getExternalFilesDir(null) ?: return failEarly("no external files directory")
        inputDirectory = File(base, INPUT_DIRECTORY)
        outputDirectory = File(base, OUTPUT_DIRECTORY)
        outputDirectory.deleteRecursively()
        outputDirectory.mkdirs()
        try {
            settings = RecognitionRunSettings.parse(extrasOf(intent))
        } catch (e: IllegalArgumentException) {
            return fail("bad start command: ${e.message}")
        }
        if (Build.VERSION.SDK_INT < MIN_API_LEVEL) {
            return fail("needs Android API $MIN_API_LEVEL or later (this is ${Build.VERSION.SDK_INT})")
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return fail("RECORD_AUDIO is not granted: open the app once and allow the microphone")
        }
        recordings = inputDirectory.listFiles { f -> f.isFile && f.extension == "wav" }
            ?.sortedBy { it.name }
            .orEmpty()
        if (recordings.isEmpty()) return fail("no .wav files in ${inputDirectory.path}")
        if (settings.useVocabulary) {
            val terms = File(inputDirectory, TERMS_FILE)
            if (!terms.isFile) return fail("biasing is on but ${terms.path} is missing")
            biasStrings = BiasingTerms.select(terms.readText(Charsets.UTF_8), settings.vocabularyLimit)
        }
        val available = if (settings.mode == RecognizerMode.ON_DEVICE) {
            SpeechRecognizer.isOnDeviceRecognitionAvailable(this)
        } else {
            SpeechRecognizer.isRecognitionAvailable(this)
        }
        if (!available) return fail("the ${settings.mode.configValue} recognizer is not available on this device")
        running = true
        createRecognizer()
        status("running")
        checkSupportThenRun()
    }

    private fun createRecognizer() {
        recognizer?.destroy()
        recognizer = if (settings.mode == RecognizerMode.ON_DEVICE) {
            SpeechRecognizer.createOnDeviceSpeechRecognizer(this)
        } else {
            SpeechRecognizer.createSpeechRecognizer(this)
        }
    }

    /** Records which languages the recognizer says it has, then starts the recordings. */
    private fun checkSupportThenRun() {
        var proceeded = false
        val proceed = Runnable {
            if (!proceeded) {
                proceeded = true
                recognizeNext()
            }
        }
        fun writeSupport(support: RecognitionSupport?, error: String?) {
            val service = try {
                Settings.Secure.getString(contentResolver, "voice_recognition_service")
            } catch (e: RuntimeException) {
                null
            }
            File(outputDirectory, SUPPORT_FILE).writeText(
                RecognitionJson.supportDocument(
                    mode = settings.mode.configValue,
                    languageTag = settings.languageTag,
                    apiLevel = Build.VERSION.SDK_INT,
                    recognitionAvailable = SpeechRecognizer.isRecognitionAvailable(this),
                    onDeviceAvailable = SpeechRecognizer.isOnDeviceRecognitionAvailable(this),
                    defaultService = service,
                    installedOnDevice = support?.installedOnDeviceLanguages,
                    supportedOnDevice = support?.supportedOnDeviceLanguages,
                    pendingOnDevice = support?.pendingOnDeviceLanguages,
                    online = support?.onlineLanguages,
                    error = error,
                ) + "\n",
                Charsets.UTF_8,
            )
        }
        recognizer?.checkRecognitionSupport(
            recognizerIntent(null),
            mainExecutor,
            object : RecognitionSupportCallback {
                override fun onSupportResult(recognitionSupport: RecognitionSupport) {
                    writeSupport(recognitionSupport, null)
                    main.post(proceed)
                }

                override fun onError(error: Int) {
                    writeSupport(null, RecognizerErrors.describe(error))
                    main.post(proceed)
                }
            },
        )
        // A recognizer that never answers the support query must not stop the run.
        main.postDelayed({
            if (!proceeded) writeSupport(null, "no answer to the support query in ${SUPPORT_WAIT_MS} ms")
            proceed.run()
        }, SUPPORT_WAIT_MS)
    }

    private fun recognizeNext() {
        if (next >= recordings.size) return finishRun()
        val file = recordings[next]
        val id = file.nameWithoutExtension
        val audio = try {
            RecognitionAudio.forUtterance(file.readBytes(), settings.trailingSilenceMs)
        } catch (e: IllegalArgumentException) {
            return recordFailure(id, "unusable recording: ${e.message}")
        } catch (e: IOException) {
            return recordFailure(id, "recording cannot be read")
        }
        val pipe = ParcelFileDescriptor.createPipe()
        val utterance = Utterance(
            id,
            audio,
            SystemClock.elapsedRealtime(),
            RecognitionTextCollector(settings.segmentedSession),
        ).also {
            it.source = pipe[0]
            current = it
        }
        view.text = "Recognizing ${next + 1}/${recordings.size}: $id"
        feed(utterance, pipe[1])
        recognizer?.setRecognitionListener(listenerFor(utterance))
        recognizer?.startListening(recognizerIntent(pipe[0]))
        utterance.timeout = Runnable {
            // The recognizer neither answered nor failed: give up on it and start a clean one.
            finish(
                utterance,
                FINISH_TIMEOUT,
                utterance.collector.outcome(),
                "no result within ${settings.resultTimeoutS} s",
                null,
            )
            recognizer?.cancel()
            createRecognizer()
        }.also { main.postDelayed(it, settings.resultTimeoutS * 1000L) }
    }

    private fun recognizerIntent(audioSource: ParcelFileDescriptor?): Intent =
        Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, settings.languageTag)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, settings.partialResults)
            // The default masks profanity ("f***"), which would cost a name its match.
            putExtra(RecognizerIntent.EXTRA_MASK_OFFENSIVE_WORDS, false)
            if (biasStrings.isNotEmpty()) {
                putStringArrayListExtra(RecognizerIntent.EXTRA_BIASING_STRINGS, biasStrings)
            }
            if (settings.detectLanguages.isNotEmpty()) {
                putExtra(RecognizerIntent.EXTRA_ENABLE_LANGUAGE_DETECTION, true)
                putStringArrayListExtra(
                    RecognizerIntent.EXTRA_LANGUAGE_DETECTION_ALLOWED_LANGUAGES,
                    ArrayList(settings.detectLanguages),
                )
            }
            if (audioSource != null) {
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, audioSource)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, PcmWav.SAMPLE_RATE)
                if (settings.segmentedSession) {
                    // The documented pairing: the session ends when the audio source is closed.
                    putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, RecognizerIntent.EXTRA_AUDIO_SOURCE)
                }
            }
        }

    /**
     * Writes the audio into the pipe the recognizer reads. Every byte accepted by the
     * pipe was read by the recognizer, apart from the pipe's own buffer, so
     * [Utterance.bytesFed] shows whether the recognizer consumed the audio source
     * (a recognizer that ignores it opens the microphone instead and the writer blocks).
     */
    private fun feed(utterance: Utterance, sink: ParcelFileDescriptor) {
        Thread {
            try {
                ParcelFileDescriptor.AutoCloseOutputStream(sink).use { out ->
                    var offset = 0
                    while (offset < utterance.audio.size) {
                        val length = minOf(FEED_CHUNK_BYTES, utterance.audio.size - offset)
                        out.write(utterance.audio, offset, length)
                        offset += length
                        utterance.bytesFed = offset.toLong()
                    }
                }
                utterance.feedCompleted = true
            } catch (e: IOException) {
                // The recognizer closed its end before the end of the audio.
            } finally {
                utterance.feedEndedAt = SystemClock.elapsedRealtime()
            }
        }.apply { isDaemon = true }.start()
    }

    private fun listenerFor(utterance: Utterance) = object : RecognitionListener {
        private fun elapsed() = SystemClock.elapsedRealtime() - utterance.startedAt

        override fun onReadyForSpeech(params: Bundle?) = logCallback(utterance, "onReadyForSpeech", params)

        override fun onBeginningOfSpeech() = logCallback(utterance, "onBeginningOfSpeech", null)

        // Too frequent to log one by one: only counted.
        override fun onRmsChanged(rmsdB: Float) {
            utterance.rmsCalls++
        }

        override fun onBufferReceived(buffer: ByteArray?) {
            utterance.bufferCalls++
        }

        override fun onEndOfSpeech() = logCallback(utterance, "onEndOfSpeech", null)

        override fun onPartialResults(partialResults: Bundle?) {
            logCallback(utterance, "onPartialResults", partialResults)
            utterance.collector.onPartialResults(textsOf(partialResults), elapsed())
        }

        override fun onSegmentResults(segmentResults: Bundle) {
            logCallback(utterance, "onSegmentResults", segmentResults)
            utterance.collector.onSegmentResults(textsOf(segmentResults), elapsed())
        }

        override fun onEndOfSegmentedSession() {
            logCallback(utterance, "onEndOfSegmentedSession", null)
            finishFromCollector(utterance, FINISH_END_OF_SEGMENTED_SESSION)
        }

        override fun onEvent(eventType: Int, params: Bundle?) =
            logCallback(utterance, "onEvent", params, "event_type=$eventType")

        override fun onLanguageDetection(results: Bundle) {
            logCallback(utterance, "onLanguageDetection", results)
            results.getString(SpeechRecognizer.DETECTED_LANGUAGE)?.let { utterance.detectedLanguage = it }
            if (results.containsKey(SpeechRecognizer.LANGUAGE_DETECTION_CONFIDENCE_LEVEL)) {
                utterance.languageConfidence =
                    results.getInt(SpeechRecognizer.LANGUAGE_DETECTION_CONFIDENCE_LEVEL)
            }
        }

        override fun onError(error: Int) {
            logCallback(utterance, "onError", null, "error=$error")
            val kept = utterance.collector.outcomeAfterError(error)
            if (kept != null) {
                finish(utterance, FINISH_ERROR_AFTER_TEXT, kept, null, error)
            } else {
                finish(
                    utterance,
                    FINISH_ERROR,
                    utterance.collector.outcome().copy(text = "", source = RecognitionTextSource.NONE),
                    RecognizerErrors.describe(error),
                    error,
                )
            }
        }

        override fun onResults(results: Bundle?) {
            logCallback(utterance, "onResults", results)
            utterance.collector.onResults(textsOf(results), elapsed())
            if (settings.segmentedSession) {
                // The end of a segmented session has its own callback; wait a moment for it
                // so a segment that follows the final bundle is not lost.
                main.postDelayed(
                    { finishFromCollector(utterance, FINISH_RESULTS_GRACE) },
                    RESULTS_GRACE_MS,
                )
            } else {
                finishFromCollector(utterance, FINISH_RESULTS)
            }
        }
    }

    /** The recognized texts a result bundle holds (`RESULTS_RECOGNITION`), if any. */
    private fun textsOf(bundle: Bundle?): List<String>? =
        bundle?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)

    /**
     * Appends one row to `callbacks.jsonl`: the callback, the time since `startListening`, every
     * bundle key with its value type, and the texts. This file holds speech text, so it is only
     * pulled with the other output files and never written to logcat.
     */
    @Suppress("DEPRECATION")
    private fun logCallback(utterance: Utterance, callback: String, bundle: Bundle?, detail: String? = null) {
        val entries = bundle?.keySet()?.associateWith { bundle.get(it) }
        append(
            CALLBACKS_FILE,
            CallbackLog.line(
                utterance.id,
                SystemClock.elapsedRealtime() - utterance.startedAt,
                callback,
                entries,
                textsOf(bundle),
                detail,
            ),
        )
    }

    private fun finishFromCollector(utterance: Utterance, trigger: String) {
        val outcome = utterance.collector.outcome()
        finish(
            utterance,
            trigger,
            outcome,
            if (outcome.text.isBlank()) "recognizer returned no text" else null,
            null,
        )
    }

    private fun finish(
        utterance: Utterance,
        trigger: String,
        outcome: RecognitionOutcome,
        error: String?,
        errorCode: Int?,
    ) {
        if (utterance.finished) return
        utterance.finished = true
        utterance.timeout?.let(main::removeCallbacks)
        val now = SystemClock.elapsedRealtime()
        val latency = now - utterance.startedAt
        val feedEnd = utterance.feedEndedAt
        append(
            TRANSCRIPTS_FILE,
            RecognitionJson.transcriptLine(utterance.id, outcome.text, utterance.detectedLanguage, latency, error),
        )
        append(
            DIAGNOSTICS_FILE,
            RecognitionJson.diagnosticsLine(
                id = utterance.id,
                totalMs = latency,
                afterFeedMs = feedEnd?.let { now - it },
                bytesFed = utterance.bytesFed,
                bytesAvailable = utterance.audio.size.toLong(),
                feedCompleted = utterance.feedCompleted,
                errorCode = errorCode,
                detectedLanguage = utterance.detectedLanguage,
                languageConfidence = utterance.languageConfidence,
                resultCount = outcome.resultCount,
                biasStringCount = biasStrings.size,
                resultSource = outcome.source.logValue,
                segmentCount = outcome.segmentCallbacks,
                partialCount = outcome.partialCallbacks,
                firstTextMs = outcome.firstTextMs,
                finishTrigger = trigger,
                rmsCalls = utterance.rmsCalls,
                bufferCalls = utterance.bufferCalls,
            ),
        )
        try {
            utterance.source?.close()
        } catch (e: IOException) {
            // Already closed.
        }
        next++
        status("running")
        main.postDelayed({ recognizeNext() }, PAUSE_BETWEEN_RECORDINGS_MS)
    }

    /** A recording that never reached the recognizer. */
    private fun recordFailure(id: String, error: String) {
        append(TRANSCRIPTS_FILE, RecognitionJson.transcriptLine(id, "", null, 0, error))
        next++
        status("running")
        main.post { recognizeNext() }
    }

    private fun finishRun() {
        running = false
        status("done")
        view.text = "Done: ${recordings.size} recordings. Pull recognizer_output with adb."
        recognizer?.destroy()
        recognizer = null
    }

    private fun fail(message: String) {
        running = false
        status("failed", message)
        view.text = "Failed: $message"
    }

    /** A failure before the output directory exists is shown only. */
    private fun failEarly(message: String) {
        view.text = "Failed: $message"
    }

    private fun status(state: String, message: String? = null) {
        File(outputDirectory, STATUS_FILE).writeText(
            RecognitionJson.statusLine(state, next, recordings.size, message) + "\n",
            Charsets.UTF_8,
        )
    }

    private fun append(name: String, line: String) {
        File(outputDirectory, name).appendText(line + "\n", Charsets.UTF_8)
    }

    @Suppress("DEPRECATION")
    private fun extrasOf(intent: Intent): Map<String, Any?> {
        val extras = intent.extras ?: return emptyMap()
        return extras.keySet().associateWith { extras.get(it) }
    }

    private companion object {
        /** Folder under the app's external files directory that the wrapper fills with `adb push`. */
        const val INPUT_DIRECTORY = "recognizer_input"

        /** Folder the wrapper pulls. */
        const val OUTPUT_DIRECTORY = "recognizer_output"
        const val TERMS_FILE = "terms.txt"
        const val TRANSCRIPTS_FILE = "transcripts.jsonl"
        const val DIAGNOSTICS_FILE = "diagnostics.jsonl"
        const val CALLBACKS_FILE = "callbacks.jsonl"
        const val SUPPORT_FILE = "support.json"
        const val STATUS_FILE = "status.json"

        /** Language detection reports (API 34) are the reason for this floor; audio sources need 33. */
        const val MIN_API_LEVEL = 34
        const val FEED_CHUNK_BYTES = 8192
        const val SUPPORT_WAIT_MS = 5_000L

        /** How long a segmented session may still deliver after a final `onResults`. */
        const val RESULTS_GRACE_MS = 1_500L

        // What ended an utterance, as written to `finish_trigger` in diagnostics.jsonl.
        const val FINISH_END_OF_SEGMENTED_SESSION = "end_of_segmented_session"
        const val FINISH_RESULTS = "results"
        const val FINISH_RESULTS_GRACE = "results_grace"
        const val FINISH_ERROR = "error"
        const val FINISH_ERROR_AFTER_TEXT = "error_after_text"
        const val FINISH_TIMEOUT = "timeout"

        /** A pause so the recognizer service has released the previous session. */
        const val PAUSE_BETWEEN_RECORDINGS_MS = 300L
    }
}
