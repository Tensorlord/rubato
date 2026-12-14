package io.github.tensorlord.rubato

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Expectations come from the Android reference (SpeechRecognizer error values,
 * RecognizerIntent audio-source defaults), the WAV file format and the bake-off
 * transcript format `{id, text, language, latency_ms, error}`, not from the code.
 */
class RecordedAudioRecognitionTest {
    private fun validExtras(): MutableMap<String, Any?> = mutableMapOf(
        "mode" to "default",
        "language_tag" to "pl-PL",
        "detect_languages" to "pl-PL,en-US",
        "use_vocabulary" to true,
        "vocabulary_limit" to 40,
        "trailing_silence_ms" to 1000,
        "result_timeout_s" to 30,
        "segmented_session" to true,
        "partial_results" to false,
    )

    /** A WAV file written byte by byte from the format description. */
    private fun wav(
        samples: ByteArray,
        channels: Int = 1,
        rate: Int = 16000,
        bits: Int = 16,
        format: Int = 1,
        before: ByteArray = ByteArray(0),
    ): ByteArray {
        fun le16(v: Int) = byteArrayOf(v.toByte(), (v shr 8).toByte())
        fun le32(v: Int) = le16(v and 0xFFFF) + le16(v ushr 16)
        val fmt = "fmt ".toByteArray() + le32(16) + le16(format) + le16(channels) + le32(rate) +
            le32(rate * channels * bits / 8) + le16(channels * bits / 8) + le16(bits)
        val data = "data".toByteArray() + le32(samples.size) + samples
        val body = "WAVE".toByteArray() + fmt + before + data
        return "RIFF".toByteArray() + le32(body.size) + body
    }

    // ---- settings ----

    @Test
    fun validExtrasGiveTheSettings() {
        val settings = RecognitionRunSettings.parse(validExtras())

        assertEquals(RecognizerMode.DEFAULT, settings.mode)
        assertEquals("pl-PL", settings.languageTag)
        assertEquals(listOf("pl-PL", "en-US"), settings.detectLanguages)
        assertTrue(settings.useVocabulary)
        assertEquals(40, settings.vocabularyLimit)
        assertEquals(1000, settings.trailingSilenceMs)
        assertEquals(30, settings.resultTimeoutS)
        assertTrue(settings.segmentedSession)
        assertFalse(settings.partialResults)
    }

    @Test
    fun theOnDeviceModeAndAnEmptyDetectionListAreAccepted() {
        val extras = validExtras().apply {
            put("mode", "on_device")
            put("detect_languages", "")
        }

        val settings = RecognitionRunSettings.parse(extras)

        assertEquals(RecognizerMode.ON_DEVICE, settings.mode)
        assertEquals(emptyList<String>(), settings.detectLanguages)
    }

    @Test
    fun everyRequiredExtraIsRequiredAndNamedWhenMissing() {
        for (key in RecognitionRunSettings.requiredExtras) {
            val extras = validExtras().apply { remove(key) }
            val error = assertThrows(IllegalArgumentException::class.java) {
                RecognitionRunSettings.parse(extras)
            }
            assertTrue("message names $key: ${error.message}", error.message!!.contains(key))
        }
    }

    @Test
    fun aValueOfTheWrongKindOrRangeIsRefused() {
        val violations = mapOf(
            "unknown mode" to ("mode" to "cloud"),
            "mode that is not text" to ("mode" to 1),
            "language that is not a tag" to ("language_tag" to "Polish (Poland)"),
            "one letter language" to ("language_tag" to "p"),
            "tag with an empty subtag" to ("language_tag" to "pl-"),
            "detect list with a bad tag" to ("detect_languages" to "pl-PL,x"),
            "vocabulary_limit 0" to ("vocabulary_limit" to 0),
            "vocabulary_limit as text" to ("vocabulary_limit" to "40"),
            "negative silence" to ("trailing_silence_ms" to -1),
            "result timeout 0" to ("result_timeout_s" to 0),
            "use_vocabulary as text" to ("use_vocabulary" to "true"),
            "segmented_session as text" to ("segmented_session" to "true"),
            "partial_results as a number" to ("partial_results" to 1),
        )
        for ((name, change) in violations) {
            val extras = validExtras().apply { put(change.first, change.second) }
            assertThrows(name, IllegalArgumentException::class.java) {
                RecognitionRunSettings.parse(extras)
            }
        }
    }

    // ---- recordings ----

    @Test
    fun theSamplesOfAWavAreItsDataChunkWithoutTheHeader() {
        val samples = byteArrayOf(0, 0, 0x34, 0x12, 0x01, 0x80.toByte())

        assertArrayEquals(samples, PcmWav.samples(wav(samples)))
    }

    @Test
    fun aChunkBeforeTheDataChunkIsSkippedIncludingItsPaddingByte() {
        val samples = byteArrayOf(1, 2, 3, 4)
        // LIST chunk of 3 bytes: padded to 4 in the file.
        val list = "LIST".toByteArray() + byteArrayOf(3, 0, 0, 0) + byteArrayOf(9, 9, 9, 0)

        assertArrayEquals(samples, PcmWav.samples(wav(samples, before = list)))
    }

    @Test
    fun aDataSizeBeyondTheFileIsCutToTheWholeSamplesPresent() {
        val file = wav(byteArrayOf(1, 2, 3, 4, 5, 6))
        // Drop the last 3 bytes: 3 bytes of data remain, one whole sample.
        val cut = file.copyOf(file.size - 3)

        assertArrayEquals(byteArrayOf(1, 2), PcmWav.samples(cut))
    }

    @Test
    fun aFileThatIsNotPcm16Mono16kHzIsRefused() {
        val samples = byteArrayOf(1, 2, 3, 4)
        val violations = mapOf(
            "stereo" to wav(samples, channels = 2),
            "44.1 kHz" to wav(samples, rate = 44100),
            "8-bit" to wav(samples, bits = 8),
            "float" to wav(samples, format = 3),
            "not a WAV" to "hello wave".toByteArray(),
            "empty" to ByteArray(0),
            "no data chunk" to wav(samples).copyOf(36),
        )
        for ((name, file) in violations) {
            assertThrows(name, IllegalArgumentException::class.java) { PcmWav.samples(file) }
        }
    }

    @Test
    fun silenceIsZeroSamplesAtSixteenKilohertz() {
        // 1000 ms x 16000 samples/s x 2 bytes.
        val silence = PcmWav.silence(1000)

        assertEquals(32000, silence.size)
        assertTrue(silence.all { it == 0.toByte() })
        assertEquals(0, PcmWav.silence(0).size)
    }

    @Test
    fun theAudioForARecognizerIsTheSamplesThenTheTrailingSilence() {
        val audio = RecognitionAudio.forUtterance(wav(byteArrayOf(7, 8)), trailingSilenceMs = 1)

        // 1 ms = 16 samples = 32 bytes of silence.
        assertEquals(2 + 32, audio.size)
        assertArrayEquals(byteArrayOf(7, 8), audio.copyOf(2))
        assertTrue(audio.drop(2).all { it == 0.toByte() })
    }

    // ---- biasing terms ----

    @Test
    fun theTermsAreTheFirstNonBlankLinesTrimmedUpToTheLimit() {
        val file = "Doda\r\n\r\n  Quebonafide  \nSanah\nMata\n"

        assertEquals(listOf("Doda", "Quebonafide", "Sanah"), BiasingTerms.select(file, 3))
        assertEquals(listOf("Doda"), BiasingTerms.select(file, 1))
        assertEquals(4, BiasingTerms.select(file, 40).size)
    }

    // ---- recognizer errors ----

    @Test
    fun errorsAreNamedByTheValuesOfTheAndroidReference() {
        assertEquals("recognizer error ERROR_NETWORK_TIMEOUT (1)", RecognizerErrors.describe(1))
        assertEquals("recognizer error ERROR_SPEECH_TIMEOUT (6)", RecognizerErrors.describe(6))
        assertEquals("recognizer error ERROR_NO_MATCH (7)", RecognizerErrors.describe(7))
        assertEquals("recognizer error ERROR_LANGUAGE_NOT_SUPPORTED (12)", RecognizerErrors.describe(12))
        assertEquals("recognizer error ERROR_LANGUAGE_UNAVAILABLE (13)", RecognizerErrors.describe(13))
        assertEquals("recognizer error UNKNOWN (99)", RecognizerErrors.describe(99))
    }

    // ---- JSON lines ----

    @Test
    fun aTranscriptLineHasTheFieldsAndOrderOfTheBakeOffFormat() {
        assertEquals(
            "{\"id\":\"pl-04\",\"text\":\"puść Doda\",\"language\":\"pl-PL\",\"latency_ms\":812,\"error\":null}",
            RecognitionJson.transcriptLine("pl-04", "puść Doda", "pl-PL", 812, null),
        )
    }

    @Test
    fun noLanguageAndAnErrorAreWrittenAsNullAndText() {
        assertEquals(
            "{\"id\":\"en-01\",\"text\":\"\",\"language\":null,\"latency_ms\":0," +
                "\"error\":\"recognizer error ERROR_NO_MATCH (7)\"}",
            RecognitionJson.transcriptLine("en-01", "", null, 0, "recognizer error ERROR_NO_MATCH (7)"),
        )
    }

    @Test
    fun quotesBackslashesAndControlCharactersAreEscaped() {
        assertEquals("\"a\\\"b\\\\c\\nd\\te\\u0001\"", RecognitionJson.string("a\"b\\c\nd\te\u0001"))
    }

    @Test
    fun theStatusFileHasStateProgressAndMessage() {
        assertEquals(
            "{\"state\":\"failed\",\"done\":3,\"total\":60,\"message\":\"no .wav files\"}",
            RecognitionJson.statusLine("failed", 3, 60, "no .wav files"),
        )
        assertEquals(
            "{\"state\":\"done\",\"done\":60,\"total\":60,\"message\":null}",
            RecognitionJson.statusLine("done", 60, 60, null),
        )
    }

    @Test
    fun theDiagnosticsLineCarriesWhatIsNotScored() {
        assertEquals(
            "{\"id\":\"mx-02\",\"total_ms\":1200,\"after_feed_ms\":300,\"bytes_fed\":96000," +
                "\"bytes_available\":96000,\"feed_completed\":true,\"error_code\":null," +
                "\"detected_language\":\"en-US\",\"language_confidence\":2,\"result_count\":1," +
                "\"bias_string_count\":40,\"result_source\":\"segment_results\",\"segment_count\":2," +
                "\"partial_count\":5,\"first_text_ms\":640,\"finish_trigger\":\"end_of_segmented_session\"," +
                "\"rms_calls\":120,\"buffer_calls\":0}",
            RecognitionJson.diagnosticsLine(
                id = "mx-02",
                totalMs = 1200,
                afterFeedMs = 300,
                bytesFed = 96000,
                bytesAvailable = 96000,
                feedCompleted = true,
                errorCode = null,
                detectedLanguage = "en-US",
                languageConfidence = 2,
                resultCount = 1,
                biasStringCount = 40,
                resultSource = "segment_results",
                segmentCount = 2,
                partialCount = 5,
                firstTextMs = 640,
                finishTrigger = "end_of_segmented_session",
                rmsCalls = 120,
                bufferCalls = 0,
            ),
        )
    }

    // ---- callback log ----

    @Test
    fun aBundleCallbackRowListsEveryKeyWithItsValueTypeAndTheTexts() {
        // Key names are the SpeechRecognizer constants of the Android reference.
        val bundle = linkedMapOf<String, Any?>(
            "results_recognition" to arrayListOf("play daft punk"),
            "confidence_scores" to floatArrayOf(0.9f),
            "detected_language" to "en-US",
            "language_detection_confidence_level" to 2,
        )

        assertEquals(
            "{\"id\":\"en-13\",\"t_ms\":812,\"callback\":\"onSegmentResults\",\"detail\":null," +
                "\"bundle\":[{\"key\":\"results_recognition\",\"type\":\"List<String>[1]\"}," +
                "{\"key\":\"confidence_scores\",\"type\":\"float[1]\"}," +
                "{\"key\":\"detected_language\",\"type\":\"String\"}," +
                "{\"key\":\"language_detection_confidence_level\",\"type\":\"Int\"}]," +
                "\"texts\":[\"play daft punk\"]}",
            CallbackLog.line("en-13", 812, "onSegmentResults", bundle, listOf("play daft punk")),
        )
    }

    @Test
    fun aCallbackWithoutABundleHasNullBundleAndTexts() {
        assertEquals(
            "{\"id\":\"en-13\",\"t_ms\":5,\"callback\":\"onEndOfSegmentedSession\",\"detail\":null," +
                "\"bundle\":null,\"texts\":null}",
            CallbackLog.line("en-13", 5, "onEndOfSegmentedSession", null, null),
        )
    }

    @Test
    fun anEmptyBundleAndAnEventDetailAreKeptApart() {
        assertEquals(
            "{\"id\":\"a\",\"t_ms\":1,\"callback\":\"onEvent\",\"detail\":\"event_type=2\"," +
                "\"bundle\":[],\"texts\":null}",
            CallbackLog.line("a", 1, "onEvent", emptyMap(), null, detail = "event_type=2"),
        )
    }

    @Test
    fun valueTypesAreNamedByKindAndLength() {
        assertEquals("null", CallbackLog.typeOf(null))
        assertEquals("List<empty>[0]", CallbackLog.typeOf(arrayListOf<String>()))
        assertEquals("List<String>[2]", CallbackLog.typeOf(arrayListOf("a", "b")))
        assertEquals("List<Float>[1]", CallbackLog.typeOf(listOf(1.5f)))
        assertEquals("float[3]", CallbackLog.typeOf(floatArrayOf(1f, 2f, 3f)))
        assertEquals("byte[2]", CallbackLog.typeOf(byteArrayOf(1, 2)))
        assertEquals("Boolean", CallbackLog.typeOf(true))
        assertEquals("Long", CallbackLog.typeOf(5L))
    }

    // ---- joining segments ----

    @Test
    fun segmentsAreJoinedInOrderWithSingleSpacesAndBlanksDropped() {
        assertEquals(
            "Play some Daft Punk",
            RecognitionSegments.join(listOf(" Play some ", "", "  ", "Daft Punk")),
        )
        assertEquals("", RecognitionSegments.join(emptyList()))
        assertEquals("", RecognitionSegments.join(listOf("", " ")))
    }

    // ---- which callback carries the text ----

    @Test
    fun aSegmentedSessionIsTheJoinedSegmentsEvenWhenTheFinalBundleIsEmpty() {
        val collector = RecognitionTextCollector(segmented = true)
        collector.onPartialResults(listOf("play"), 300)
        collector.onSegmentResults(listOf("Play some"), 400)
        collector.onSegmentResults(listOf(""), 900)
        collector.onSegmentResults(listOf("Daft Punk"), 1200)
        collector.onResults(emptyList(), 1300)

        val outcome = collector.outcome()

        assertEquals("Play some Daft Punk", outcome.text)
        assertEquals(RecognitionTextSource.SEGMENTS, outcome.source)
        assertEquals(3, outcome.segmentCallbacks)
        assertEquals(1, outcome.partialCallbacks)
        assertEquals(0, outcome.resultCount)
        assertEquals(300L, outcome.firstTextMs)
    }

    @Test
    fun aPlainSessionIsTheFirstFinalResultEvenWhenPartialsExist() {
        val collector = RecognitionTextCollector(segmented = false)
        collector.onPartialResults(listOf("pla"), 100)
        collector.onResults(listOf("Play Daft Punk", "play daft punk"), 700)

        val outcome = collector.outcome()

        assertEquals("Play Daft Punk", outcome.text)
        assertEquals(RecognitionTextSource.RESULTS, outcome.source)
        assertEquals(2, outcome.resultCount)
        assertEquals(100L, outcome.firstTextMs)
    }

    @Test
    fun aSegmentedSessionWithTextInTheFinalBundleOnlyUsesTheFinalBundle() {
        val collector = RecognitionTextCollector(segmented = true)
        collector.onResults(listOf("Next track"), 500)

        assertEquals("Next track", collector.outcome().text)
        assertEquals(RecognitionTextSource.RESULTS, collector.outcome().source)
    }

    @Test
    fun theLastNonBlankPartialIsTheFallbackWhenNothingFinalCame() {
        val collector = RecognitionTextCollector(segmented = true)
        collector.onPartialResults(listOf("play"), 100)
        collector.onPartialResults(listOf("play daft"), 200)
        collector.onPartialResults(emptyList(), 250)
        collector.onPartialResults(listOf(" "), 260)
        collector.onResults(null, 300)

        val outcome = collector.outcome()

        assertEquals("play daft", outcome.text)
        assertEquals(RecognitionTextSource.PARTIALS, outcome.source)
        assertEquals(4, outcome.partialCallbacks)
    }

    @Test
    fun noTextAnywhereIsAnEmptyOutcomeWithNoSource() {
        val collector = RecognitionTextCollector(segmented = true)
        collector.onSegmentResults(listOf(""), 300)
        collector.onResults(emptyList(), 400)

        val outcome = collector.outcome()

        assertEquals("", outcome.text)
        assertEquals(RecognitionTextSource.NONE, outcome.source)
        assertNull(outcome.firstTextMs)
        assertEquals(1, outcome.segmentCallbacks)
    }

    @Test
    fun aMissingBundleListCountsAsNoTexts() {
        val collector = RecognitionTextCollector(segmented = false)
        collector.onSegmentResults(null, 10)
        collector.onResults(null, 20)

        assertEquals(RecognitionTextSource.NONE, collector.outcome().source)
    }

    @Test
    fun theFirstNonBlankHypothesisOfABundleIsTheText() {
        val collector = RecognitionTextCollector(segmented = false)
        collector.onResults(listOf("", "second", "third"), 10)

        assertEquals("second", collector.outcome().text)
    }

    @Test
    fun anErrorAfterSegmentsKeepsTheTextOnlyForNoMatchAndSpeechTimeout() {
        val collector = RecognitionTextCollector(segmented = true)
        collector.onSegmentResults(listOf("Next track"), 400)

        // ERROR_SPEECH_TIMEOUT (6) and ERROR_NO_MATCH (7) after speech are the silent tail.
        assertEquals("Next track", collector.outcomeAfterError(6)!!.text)
        assertEquals("Next track", collector.outcomeAfterError(7)!!.text)
        // ERROR_NETWORK (2) and ERROR_SERVER (4) lose the utterance.
        assertNull(collector.outcomeAfterError(2))
        assertNull(collector.outcomeAfterError(4))
    }

    @Test
    fun anErrorWithOnlyPartialsOrNothingKeepsNoText() {
        val partialsOnly = RecognitionTextCollector(segmented = true)
        partialsOnly.onPartialResults(listOf("play"), 100)
        assertNull(partialsOnly.outcomeAfterError(7))
        assertNull(RecognitionTextCollector(segmented = false).outcomeAfterError(7))
    }

    @Test
    fun theSupportDocumentListsTheLanguagesTheSystemReports() {
        assertEquals(
            "{\"mode\":\"on_device\",\"language_tag\":\"pl-PL\",\"api_level\":36," +
                "\"recognition_available\":true,\"on_device_available\":true," +
                "\"default_service\":\"example.recognizer/Service\"," +
                "\"installed_on_device_languages\":[\"en-US\"]," +
                "\"supported_on_device_languages\":[\"pl-PL\"]," +
                "\"pending_on_device_languages\":[]," +
                "\"online_languages\":null,\"error\":null}",
            RecognitionJson.supportDocument(
                mode = "on_device",
                languageTag = "pl-PL",
                apiLevel = 36,
                recognitionAvailable = true,
                onDeviceAvailable = true,
                defaultService = "example.recognizer/Service",
                installedOnDevice = listOf("en-US"),
                supportedOnDevice = listOf("pl-PL"),
                pendingOnDevice = emptyList(),
                online = null,
                error = null,
            ),
        )
    }
}
