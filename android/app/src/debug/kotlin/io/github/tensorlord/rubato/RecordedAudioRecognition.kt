package io.github.tensorlord.rubato

import java.io.ByteArrayOutputStream

// Debug-only (src/debug): the pure parts of running the Android system speech
// recognizer over recorded audio, so a bake-off can score it next to the
// cloud engines. The Activity that drives it is RecordedAudioRecognitionActivity;
// nothing here is in a release build.

/** Which recognizer the harness asks the system for. */
enum class RecognizerMode(val configValue: String) {
    /** `SpeechRecognizer.createSpeechRecognizer`: the system default, as the app's system backend uses. */
    DEFAULT("default"),

    /** `SpeechRecognizer.createOnDeviceSpeechRecognizer`. */
    ON_DEVICE("on_device"),
}

/**
 * Settings of one run. Every value comes from the start command's intent
 * extras (the wrapper copies them from the candidate list); the harness has
 * no defaults of its own, so a missing or malformed extra stops the run.
 */
data class RecognitionRunSettings(
    val mode: RecognizerMode,
    val languageTag: String,
    /** Languages the recognizer may report; empty switches language detection off. */
    val detectLanguages: List<String>,
    val useVocabulary: Boolean,
    val vocabularyLimit: Int,
    val trailingSilenceMs: Int,
    val resultTimeoutS: Int,
    /**
     * Ask for a segmented session (`EXTRA_SEGMENTED_SESSION` = `EXTRA_AUDIO_SOURCE`): the
     * text then arrives per segment in `onSegmentResults`, not in `onResults`.
     */
    val segmentedSession: Boolean,
    /** Ask for partial results (`EXTRA_PARTIAL_RESULTS`); the last one is the fallback text. */
    val partialResults: Boolean,
) {
    companion object {
        const val EXTRA_MODE = "mode"
        const val EXTRA_LANGUAGE_TAG = "language_tag"
        const val EXTRA_DETECT_LANGUAGES = "detect_languages"
        const val EXTRA_USE_VOCABULARY = "use_vocabulary"
        const val EXTRA_VOCABULARY_LIMIT = "vocabulary_limit"
        const val EXTRA_TRAILING_SILENCE_MS = "trailing_silence_ms"
        const val EXTRA_RESULT_TIMEOUT_S = "result_timeout_s"
        const val EXTRA_SEGMENTED_SESSION = "segmented_session"
        const val EXTRA_PARTIAL_RESULTS = "partial_results"

        /** Every extra the start command must carry. */
        val requiredExtras: Set<String> = linkedSetOf(
            EXTRA_MODE,
            EXTRA_LANGUAGE_TAG,
            EXTRA_DETECT_LANGUAGES,
            EXTRA_USE_VOCABULARY,
            EXTRA_VOCABULARY_LIMIT,
            EXTRA_TRAILING_SILENCE_MS,
            EXTRA_RESULT_TIMEOUT_S,
            EXTRA_SEGMENTED_SESSION,
            EXTRA_PARTIAL_RESULTS,
        )

        /**
         * Reads the settings from the extras of the start intent. Throws
         * [IllegalArgumentException] naming the extra that is missing or wrong.
         */
        fun parse(extras: Map<String, Any?>): RecognitionRunSettings {
            val missing = requiredExtras.filter { it !in extras }
            require(missing.isEmpty()) { "missing extras: ${missing.joinToString(", ")}" }
            val modeText = text(extras, EXTRA_MODE)
            val mode = RecognizerMode.values().firstOrNull { it.configValue == modeText }
                ?: throw IllegalArgumentException(
                    "$EXTRA_MODE must be ${RecognizerMode.values().joinToString(" or ") { it.configValue }}",
                )
            val tag = text(extras, EXTRA_LANGUAGE_TAG)
            require(isLanguageTag(tag)) { "$EXTRA_LANGUAGE_TAG must be an IETF language tag" }
            val detect = text(extras, EXTRA_DETECT_LANGUAGES, allowEmpty = true)
                .split(',')
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            detect.forEach {
                require(isLanguageTag(it)) { "$EXTRA_DETECT_LANGUAGES must list IETF language tags" }
            }
            val vocabularyLimit = int(extras, EXTRA_VOCABULARY_LIMIT, 1, 200)
            val trailingSilenceMs = int(extras, EXTRA_TRAILING_SILENCE_MS, 0, 10_000)
            val resultTimeoutS = int(extras, EXTRA_RESULT_TIMEOUT_S, 1, 120)
            val useVocabulary = boolean(extras, EXTRA_USE_VOCABULARY)
            val segmentedSession = boolean(extras, EXTRA_SEGMENTED_SESSION)
            val partialResults = boolean(extras, EXTRA_PARTIAL_RESULTS)
            return RecognitionRunSettings(
                mode = mode,
                languageTag = tag,
                detectLanguages = detect,
                useVocabulary = useVocabulary,
                vocabularyLimit = vocabularyLimit,
                trailingSilenceMs = trailingSilenceMs,
                resultTimeoutS = resultTimeoutS,
                segmentedSession = segmentedSession,
                partialResults = partialResults,
            )
        }

        private fun boolean(extras: Map<String, Any?>, key: String): Boolean =
            extras[key] as? Boolean ?: throw IllegalArgumentException("$key must be a boolean")

        private fun text(extras: Map<String, Any?>, key: String, allowEmpty: Boolean = false): String {
            val value = extras[key] as? String
                ?: throw IllegalArgumentException("$key must be text")
            require(allowEmpty || value.isNotBlank()) { "$key must not be empty" }
            return value
        }

        private fun int(extras: Map<String, Any?>, key: String, min: Int, max: Int): Int {
            val value = extras[key] as? Int
                ?: throw IllegalArgumentException("$key must be an integer")
            require(value in min..max) { "$key must be from $min to $max" }
            return value
        }

        /** Language tag grammar: letters, then `-` subtags of letters and digits (`pl-PL`, `en-US`). */
        private fun isLanguageTag(tag: String): Boolean {
            val parts = tag.split('-')
            val primary = parts.first()
            if (primary.length !in 2..3 || !primary.all { it in 'a'..'z' || it in 'A'..'Z' }) return false
            return parts.drop(1).all { part ->
                part.length in 2..8 && part.all { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' }
            }
        }
    }
}

/** What a recording is: PCM16 little-endian mono samples at 16 kHz. */
object PcmWav {
    const val SAMPLE_RATE = 16_000
    const val BYTES_PER_SAMPLE = 2

    /**
     * The raw samples of a PCM16, mono, 16 kHz WAV file, without its header (the recognizer's
     * audio source takes raw samples). Throws [IllegalArgumentException] for any other file.
     */
    fun samples(file: ByteArray): ByteArray {
        require(file.size >= 12 && tag(file, 0) == "RIFF" && tag(file, 8) == "WAVE") {
            "not a RIFF/WAVE file"
        }
        var offset = 12
        var formatSeen = false
        while (offset + 8 <= file.size) {
            val id = tag(file, offset)
            val size = uint32(file, offset + 4)
            val body = offset + 8
            if (id == "fmt ") {
                require(size >= 16 && body + 16 <= file.size) { "truncated fmt chunk" }
                val format = uint16(file, body)
                val channels = uint16(file, body + 2)
                val rate = uint32(file, body + 4)
                val bits = uint16(file, body + 14)
                require(format == 1 && channels == 1 && bits == 16 && rate == SAMPLE_RATE.toLong()) {
                    "WAV must be PCM16, mono, $SAMPLE_RATE Hz"
                }
                formatSeen = true
            } else if (id == "data") {
                require(formatSeen) { "data before fmt chunk" }
                val available = (file.size - body).toLong()
                val length = (minOf(size, available) / BYTES_PER_SAMPLE * BYTES_PER_SAMPLE).toInt()
                return file.copyOfRange(body, body + length)
            }
            offset = (body + size + (size and 1L)).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        }
        throw IllegalArgumentException("no data chunk")
    }

    /** [durationMs] of digital silence as PCM16 samples. */
    fun silence(durationMs: Int): ByteArray =
        ByteArray(durationMs * SAMPLE_RATE / 1000 * BYTES_PER_SAMPLE)

    private fun tag(bytes: ByteArray, offset: Int): String =
        String(bytes, offset, 4, Charsets.US_ASCII)

    private fun uint16(bytes: ByteArray, offset: Int): Int =
        (bytes[offset].toInt() and 0xFF) or ((bytes[offset + 1].toInt() and 0xFF) shl 8)

    private fun uint32(bytes: ByteArray, offset: Int): Long =
        uint16(bytes, offset).toLong() or (uint16(bytes, offset + 2).toLong() shl 16)
}

/** The vocabulary file: one term per line, best first, as the host runner reads it. */
object BiasingTerms {
    /** The first [limit] non-blank lines, trimmed. */
    fun select(fileText: String, limit: Int): ArrayList<String> {
        val terms = ArrayList<String>()
        for (line in fileText.lineSequence()) {
            val term = line.trim()
            if (term.isEmpty()) continue
            if (terms.size >= limit) break
            terms.add(term)
        }
        return terms
    }
}

/** The name of a `SpeechRecognizer.ERROR_*` code (values from the Android reference). */
object RecognizerErrors {
    private val names = mapOf(
        1 to "ERROR_NETWORK_TIMEOUT",
        2 to "ERROR_NETWORK",
        3 to "ERROR_AUDIO",
        4 to "ERROR_SERVER",
        5 to "ERROR_CLIENT",
        6 to "ERROR_SPEECH_TIMEOUT",
        7 to "ERROR_NO_MATCH",
        8 to "ERROR_RECOGNIZER_BUSY",
        9 to "ERROR_INSUFFICIENT_PERMISSIONS",
        10 to "ERROR_TOO_MANY_REQUESTS",
        11 to "ERROR_SERVER_DISCONNECTED",
        12 to "ERROR_LANGUAGE_NOT_SUPPORTED",
        13 to "ERROR_LANGUAGE_UNAVAILABLE",
        14 to "ERROR_CANNOT_CHECK_SUPPORT",
        15 to "ERROR_CANNOT_LISTEN_TO_DOWNLOAD_EVENTS",
    )

    fun describe(code: Int): String = "recognizer error ${names[code] ?: "UNKNOWN"} ($code)"
}

/** JSON lines the harness writes; the transcripts line has the format the bake-off scorer reads. */
object RecognitionJson {
    /** `{id, text, language, latency_ms, error}`, the transcript row of every bake-off candidate. */
    fun transcriptLine(id: String, text: String, language: String?, latencyMs: Long, error: String?): String =
        "{" +
            "\"id\":${string(id)}," +
            "\"text\":${string(text)}," +
            "\"language\":${nullable(language)}," +
            "\"latency_ms\":$latencyMs," +
            "\"error\":${nullable(error)}" +
            "}"

    /** Per-utterance facts that are not part of the scored format. */
    fun diagnosticsLine(
        id: String,
        totalMs: Long,
        afterFeedMs: Long?,
        bytesFed: Long,
        bytesAvailable: Long,
        feedCompleted: Boolean,
        errorCode: Int?,
        detectedLanguage: String?,
        languageConfidence: Int?,
        resultCount: Int,
        biasStringCount: Int,
        resultSource: String,
        segmentCount: Int,
        partialCount: Int,
        firstTextMs: Long?,
        finishTrigger: String,
        rmsCalls: Int,
        bufferCalls: Int,
    ): String =
        "{" +
            "\"id\":${string(id)}," +
            "\"total_ms\":$totalMs," +
            "\"after_feed_ms\":${afterFeedMs ?: "null"}," +
            "\"bytes_fed\":$bytesFed," +
            "\"bytes_available\":$bytesAvailable," +
            "\"feed_completed\":$feedCompleted," +
            "\"error_code\":${errorCode ?: "null"}," +
            "\"detected_language\":${nullable(detectedLanguage)}," +
            "\"language_confidence\":${languageConfidence ?: "null"}," +
            "\"result_count\":$resultCount," +
            "\"bias_string_count\":$biasStringCount," +
            "\"result_source\":${string(resultSource)}," +
            "\"segment_count\":$segmentCount," +
            "\"partial_count\":$partialCount," +
            "\"first_text_ms\":${firstTextMs ?: "null"}," +
            "\"finish_trigger\":${string(finishTrigger)}," +
            "\"rms_calls\":$rmsCalls," +
            "\"buffer_calls\":$bufferCalls" +
            "}"

    /**
     * What the system says about the recognizer and its languages
     * (`RecognitionSupport`): the run's evidence for which Polish pack was used.
     */
    fun supportDocument(
        mode: String,
        languageTag: String,
        apiLevel: Int,
        recognitionAvailable: Boolean,
        onDeviceAvailable: Boolean,
        defaultService: String?,
        installedOnDevice: List<String>?,
        supportedOnDevice: List<String>?,
        pendingOnDevice: List<String>?,
        online: List<String>?,
        error: String?,
    ): String =
        "{" +
            "\"mode\":${string(mode)}," +
            "\"language_tag\":${string(languageTag)}," +
            "\"api_level\":$apiLevel," +
            "\"recognition_available\":$recognitionAvailable," +
            "\"on_device_available\":$onDeviceAvailable," +
            "\"default_service\":${nullable(defaultService)}," +
            "\"installed_on_device_languages\":${list(installedOnDevice)}," +
            "\"supported_on_device_languages\":${list(supportedOnDevice)}," +
            "\"pending_on_device_languages\":${list(pendingOnDevice)}," +
            "\"online_languages\":${list(online)}," +
            "\"error\":${nullable(error)}" +
            "}"

    /** The progress file the wrapper polls: `state` is `running`, `done` or `failed`. */
    fun statusLine(state: String, done: Int, total: Int, message: String?): String =
        "{\"state\":${string(state)},\"done\":$done,\"total\":$total,\"message\":${nullable(message)}}"

    fun string(value: String): String {
        val out = StringBuilder("\"")
        for (c in value) {
            when {
                c == '"' -> out.append("\\\"")
                c == '\\' -> out.append("\\\\")
                c == '\n' -> out.append("\\n")
                c == '\r' -> out.append("\\r")
                c == '\t' -> out.append("\\t")
                c < ' ' -> out.append(String.format("\\u%04x", c.code))
                else -> out.append(c)
            }
        }
        return out.append('"').toString()
    }

    private fun nullable(value: String?): String = value?.let(::string) ?: "null"

    private fun list(values: List<String>?): String =
        values?.joinToString(",", "[", "]") { string(it) } ?: "null"
}

/**
 * One row per recognizer callback, the debug evidence of which callback carries the
 * text: the callback name, the milliseconds since `startListening`, every bundle key
 * with the type of its value, and the recognized texts the bundle holds. The rows
 * hold speech text, so they stay in the pulled files and never go to logcat.
 */
object CallbackLog {
    fun line(
        id: String,
        tMs: Long,
        callback: String,
        bundle: Map<String, Any?>?,
        texts: List<String>?,
        detail: String? = null,
    ): String {
        val keys = bundle?.entries?.joinToString(",", "[", "]") { (key, value) ->
            "{\"key\":${RecognitionJson.string(key)},\"type\":${RecognitionJson.string(typeOf(value))}}"
        } ?: "null"
        val textList = texts?.joinToString(",", "[", "]") { RecognitionJson.string(it) } ?: "null"
        return "{" +
            "\"id\":${RecognitionJson.string(id)}," +
            "\"t_ms\":$tMs," +
            "\"callback\":${RecognitionJson.string(callback)}," +
            "\"detail\":${detail?.let(RecognitionJson::string) ?: "null"}," +
            "\"bundle\":$keys," +
            "\"texts\":$textList" +
            "}"
    }

    /** The kind of a bundle value, with the length of an array or list (`List<String>[1]`, `float[3]`). */
    fun typeOf(value: Any?): String = when (value) {
        null -> "null"
        is String -> "String"
        is Int -> "Int"
        is Long -> "Long"
        is Float -> "Float"
        is Double -> "Double"
        is Boolean -> "Boolean"
        is FloatArray -> "float[${value.size}]"
        is IntArray -> "int[${value.size}]"
        is ByteArray -> "byte[${value.size}]"
        is List<*> -> {
            val kinds = value.map { typeOf(it) }.distinct()
            "List<${if (kinds.isEmpty()) "empty" else kinds.joinToString("|")}>[${value.size}]"
        }
        else -> value.javaClass.simpleName
    }
}

/** Where the final text of an utterance came from. */
enum class RecognitionTextSource(val logValue: String) {
    /** The texts of the `onSegmentResults` callbacks, joined. */
    SEGMENTS("segment_results"),

    /** The first hypothesis of `onResults`. */
    RESULTS("results"),

    /** The last non-blank `onPartialResults` text, used only when nothing final carried text. */
    PARTIALS("partial_results"),

    NONE("none"),
}

/** Joining the texts of the segments of one segmented session. */
object RecognitionSegments {
    /** Segments in the order they arrived, each trimmed, blank ones dropped, one space between. */
    fun join(segments: List<String>): String =
        segments.map { it.trim() }.filter { it.isNotEmpty() }.joinToString(" ")
}

/** What the collector decided for one utterance. */
data class RecognitionOutcome(
    val text: String,
    val source: RecognitionTextSource,
    /** Number of `onSegmentResults` calls, blank or not. */
    val segmentCallbacks: Int,
    val partialCallbacks: Int,
    /** Size of the hypothesis list of `onResults` (0 when it had no texts). */
    val resultCount: Int,
    /** Milliseconds since `startListening` of the first callback that carried any text. */
    val firstTextMs: Long?,
)

/**
 * Collects what the recognizer calls back with and decides which callback carries the
 * text of the utterance. A segmented session ([segmented]) prefers the joined segments,
 * a plain one the final results; either falls back to the other final source and then to
 * the last partial result.
 */
class RecognitionTextCollector(private val segmented: Boolean) {
    private val segments = ArrayList<String>()
    private var segmentCallbacks = 0
    private var partialCallbacks = 0
    private var resultCount = 0
    private var resultText = ""
    private var lastPartial = ""
    private var firstTextMs: Long? = null

    fun onPartialResults(texts: List<String>?, atMs: Long) {
        partialCallbacks++
        val text = firstText(texts)
        if (text.isNotEmpty()) {
            lastPartial = text
            noteText(atMs)
        }
    }

    fun onSegmentResults(texts: List<String>?, atMs: Long) {
        segmentCallbacks++
        val text = firstText(texts)
        segments.add(text)
        if (text.isNotEmpty()) noteText(atMs)
    }

    fun onResults(texts: List<String>?, atMs: Long) {
        resultCount = texts?.size ?: 0
        resultText = firstText(texts)
        if (resultText.isNotEmpty()) noteText(atMs)
    }

    fun outcome(): RecognitionOutcome {
        val joined = RecognitionSegments.join(segments)
        val finals = if (segmented) {
            listOf(RecognitionTextSource.SEGMENTS to joined, RecognitionTextSource.RESULTS to resultText)
        } else {
            listOf(RecognitionTextSource.RESULTS to resultText, RecognitionTextSource.SEGMENTS to joined)
        }
        val chosen = (finals + (RecognitionTextSource.PARTIALS to lastPartial))
            .firstOrNull { it.second.isNotEmpty() }
        return RecognitionOutcome(
            text = chosen?.second.orEmpty(),
            source = chosen?.first ?: RecognitionTextSource.NONE,
            segmentCallbacks = segmentCallbacks,
            partialCallbacks = partialCallbacks,
            resultCount = resultCount,
            firstTextMs = firstTextMs,
        )
    }

    /**
     * The outcome to keep when the recognizer reports [errorCode] after speech: the
     * silent tail of a segmented session ends with `ERROR_SPEECH_TIMEOUT` (6) or
     * `ERROR_NO_MATCH` (7), and the final text is then what the segments carried. Any
     * other error, or an error with only partial text, loses the utterance (null).
     */
    fun outcomeAfterError(errorCode: Int): RecognitionOutcome? {
        if (errorCode != ERROR_SPEECH_TIMEOUT && errorCode != ERROR_NO_MATCH) return null
        return outcome().takeIf {
            it.source == RecognitionTextSource.SEGMENTS || it.source == RecognitionTextSource.RESULTS
        }
    }

    private fun firstText(texts: List<String>?): String =
        texts.orEmpty().map { it.trim() }.firstOrNull { it.isNotEmpty() }.orEmpty()

    private fun noteText(atMs: Long) {
        if (firstTextMs == null) firstTextMs = atMs
    }

    private companion object {
        /** Values of `SpeechRecognizer.ERROR_SPEECH_TIMEOUT` and `ERROR_NO_MATCH` (Android reference). */
        const val ERROR_SPEECH_TIMEOUT = 6
        const val ERROR_NO_MATCH = 7
    }
}

/** Builds the raw audio the recognizer reads: the recording's samples, then silence. */
object RecognitionAudio {
    fun forUtterance(wavFile: ByteArray, trailingSilenceMs: Int): ByteArray {
        val samples = PcmWav.samples(wavFile)
        val out = ByteArrayOutputStream(samples.size + trailingSilenceMs * 32)
        out.write(samples)
        out.write(PcmWav.silence(trailingSilenceMs))
        return out.toByteArray()
    }
}
