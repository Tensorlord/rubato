package io.github.tensorlord.rubato

import java.io.File
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private const val FRAME_SAMPLES = 512
private const val STEP_SAMPLES = 1_280
private const val GENERATION = 7L
private const val WAIT_MS = 10_000L

/** Sample at stream position p: a ramp that is never constant across a frame. */
private fun sampleAt(position: Long): Short = ((position * 31) % 20_000 - 10_000).toShort()

/**
 * Stands in for the capture and evaluation threads: delivers frames of the
 * synthetic stream and scores them like the detector does, one record per
 * 1,280 new samples with the score equal to step / 1000. [recorderLive] turns
 * true when the first frame is delivered, as the real recorder exists only
 * once the capture thread runs. The evaluator scores [scoreLagFrames] frames
 * behind the capture, as it does while an inference is running. With [wakes]
 * every record is a wake; [scoredFrames] holds, per scored frame with a step,
 * the frame's stream position and the wake flags handed back for the app.
 */
private class FakeWakeStream(
    private val service: WakeStreamCaptureService,
    private val recorderLive: AtomicBoolean = AtomicBoolean(true),
    private val scoreLagFrames: Int = 0,
    private val wakes: Boolean = false,
) {
    private var delivered = 0L
    private var scored = 0L
    val scoredFrames = mutableListOf<Pair<Long, List<Boolean>>>()

    fun deliverFrame() {
        val start = delivered
        val frame = ShortArray(FRAME_SAMPLES) { sampleAt(start + it) }
        recorderLive.set(true)
        service.onFrame(GENERATION, frame, captureStartUs = start * 1_000_000L / 16_000L)
        delivered += FRAME_SAMPLES
        while (delivered - scored > scoreLagFrames * FRAME_SAMPLES.toLong()) scoreFrame()
    }

    private fun scoreFrame() {
        val frameStart = scored
        val stepsBefore = scored / STEP_SAMPLES
        scored += FRAME_SAMPLES
        val stepsAfter = scored / STEP_SAMPLES
        val records = (stepsBefore until stepsAfter).map { step ->
            ScoreRecord(
                sequence = 0L,
                step = step,
                windowStartUs = 0L,
                captureEndUs = (step + 1) * STEP_SAMPLES * 1_000_000L / 16_000L,
                score = step / 1000f,
                wake = wakes,
            )
        }
        val forApp = service.onFrameScored(GENERATION, FRAME_SAMPLES, (scored % STEP_SAMPLES).toInt(), records)
        if (forApp.isNotEmpty()) scoredFrames.add(frameStart to forApp.map { it.wake })
    }
}

class WakeStreamCaptureServiceTest {
    @get:Rule
    val folder = TemporaryFolder()

    private fun newService(recorderLive: AtomicBoolean = AtomicBoolean(true)): Pair<WakeStreamCaptureService, File> {
        val directory = File(folder.root, "wake_stream_capture")
        val service = WakeStreamCaptureService(
            directory,
            wallClockMs = { 1_762_700_000_000L },
            pollIntervalMs = 2L,
            scoreDrainTimeoutMs = 1_000L,
        )
        service.onCaptureStarted(GENERATION) {
            if (recorderLive.get()) {
                mapOf("audio_session_id" to 42, "routed_input_device" to mapOf("type" to 15))
            } else {
                null
            }
        }
        return service to directory
    }

    /** Written and renamed like the host does, so the watcher never reads a half-written request. */
    private fun request(directory: File, text: String) {
        directory.mkdirs()
        val partial = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME + ".partial")
        partial.writeText(text)
        check(partial.renameTo(File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)))
    }

    /** Delivers frames until [done] holds, so the watcher thread may arm at any frame. */
    private fun deliverUntil(stream: FakeWakeStream, directory: File, done: () -> Boolean) {
        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (!done()) {
            check(System.nanoTime() < deadline) {
                "timed out waiting for the recording; files: ${directory.list()?.toList()}, " +
                    "error: ${File(directory, WakeStreamCaptureRequest.ERROR_FILE_NAME).takeIf { it.exists() }?.readText()}"
            }
            stream.deliverFrame()
            Thread.sleep(1)
        }
    }

    private fun sidecars(directory: File): List<File> =
        directory.listFiles { file -> file.name.startsWith("wake-stream-") && file.name.endsWith(".json") }
            .orEmpty().toList()

    @Test
    fun aRequestProducesPcmAndASidecarWithTheScoresOfThoseSamples() {
        val (service, directory) = newService()
        val stream = FakeWakeStream(service)
        request(directory, """{"seconds": 2}""")

        deliverUntil(stream, directory) { sidecars(directory).isNotEmpty() }
        service.onCaptureStopped()

        val sidecar = JSONObject(sidecars(directory).single().readText())
        val pcm = File(directory, sidecar.getString("pcm_file")).readBytes()
        val first = sidecar.getLong("first_sample_stream_index")
        assertEquals(2 * 16_000, sidecar.getInt("sample_count"))
        assertEquals(2 * 16_000 * 2, pcm.size)
        assertEquals("full", sidecar.getString("stop_reason"))
        assertEquals(GENERATION, sidecar.getLong("capture_generation"))
        assertEquals(16_000, sidecar.getInt("sample_rate_hz"))
        assertEquals("pcm_s16le", sidecar.getString("sample_format"))
        assertEquals(
            MessageDigest.getInstance("SHA-256").digest(pcm).joinToString("") { "%02x".format(it) },
            sidecar.getString("pcm_sha256"),
        )
        assertEquals(42, sidecar.getJSONObject("recorder_at_start").getInt("audio_session_id"))
        // The file holds the exact stream samples from the first recorded one.
        for (position in listOf(0, 1, 511, 512, 15_999, 31_999)) {
            val value = (pcm[position * 2].toInt() and 0xff) or (pcm[position * 2 + 1].toInt() shl 8)
            assertEquals(sampleAt(first + position).toInt(), value)
        }
        // Step s scored the 1,280 samples ending at (s + 1) * 1,280 of the stream.
        val scores = sidecar.getJSONArray("scores")
        assertTrue(sidecar.getBoolean("scores_complete"))
        assertTrue(scores.length() > 0)
        for (index in 0 until scores.length()) {
            val row = scores.getJSONObject(index)
            val step = row.getLong("step")
            assertEquals((step + 1) * STEP_SAMPLES, first + row.getLong("end_sample"))
            assertEquals(step / 1000.0, row.getDouble("score"), 1e-6)
            assertTrue(row.getLong("end_sample") in 1..(2 * 16_000))
        }
        // Consecutive kept steps are one 1,280-sample step apart and none is missing.
        for (index in 1 until scores.length()) {
            assertEquals(
                scores.getJSONObject(index - 1).getLong("step") + 1,
                scores.getJSONObject(index).getLong("step"),
            )
        }
        // 32,000 recorded samples contain exactly 25 step ends.
        assertEquals(25, scores.length())
    }

    @Test
    fun theAppSeesNoWakeOfARecordingWhileTheSidecarKeepsEveryWake() {
        val (service, directory) = newService()
        // The evaluator runs three frames behind, so recorded frames are scored after the recording has ended.
        val stream = FakeWakeStream(service, scoreLagFrames = 3, wakes = true)
        repeat(20) { stream.deliverFrame() }
        val beforeRequest = stream.scoredFrames.toList()
        request(directory, """{"seconds": 2}""")

        deliverUntil(stream, directory) { sidecars(directory).isNotEmpty() }
        repeat(20) { stream.deliverFrame() }
        service.onCaptureStopped()

        val sidecar = JSONObject(sidecars(directory).single().readText())
        val first = sidecar.getLong("first_sample_stream_index")
        val end = first + sidecar.getInt("sample_count")
        assertEquals("full", sidecar.getString("stop_reason"))
        assertEquals(2 * 16_000, sidecar.getInt("sample_count"))
        assertEquals("withheld", sidecar.getString("wake_handoff"))
        val scores = sidecar.getJSONArray("scores")
        assertEquals(25, scores.length())
        for (index in 0 until scores.length()) assertTrue(scores.getJSONObject(index).getBoolean("wake"))
        assertTrue(beforeRequest.isNotEmpty())
        assertTrue(beforeRequest.all { (_, wakes) -> wakes.all { it } })
        val recorded = stream.scoredFrames.filter { (start, _) -> start + FRAME_SAMPLES > first && start < end }
        assertTrue(recorded.isNotEmpty())
        assertEquals(emptyList<Pair<Long, List<Boolean>>>(), recorded.filter { (_, wakes) -> wakes.any { it } })
        val after = stream.scoredFrames.filter { (start, _) -> start >= end }
        assertTrue(after.isNotEmpty())
        assertEquals(emptyList<Pair<Long, List<Boolean>>>(), after.filter { (_, wakes) -> !wakes.all { it } })
    }

    @Test
    fun anAcceptedRequestWithholdsWakesBeforeItsFirstSampleIsRecorded() {
        val (service, directory) = newService()
        request(directory, """{"seconds": 10}""")
        val requestFile = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (requestFile.exists() && System.nanoTime() < deadline) Thread.sleep(1)
        // The watcher arms the capture right after it removes the request file.
        Thread.sleep(100)

        // A frame that was captured before the request was taken is scored now; no sample is recorded yet.
        val forApp = service.onFrameScored(GENERATION, STEP_SAMPLES, 0, listOf(wakeRecord()))
        service.onCaptureStopped()

        assertEquals(listOf(false), forApp.map { it.wake })
    }

    private fun wakeRecord() = ScoreRecord(
        sequence = 0L,
        step = 0L,
        windowStartUs = 0L,
        captureEndUs = 80_000L,
        score = 0.99f,
        wake = true,
    )

    @Test
    fun stoppingTheCaptureWritesWhatWasRecorded() {
        val (service, directory) = newService()
        val stream = FakeWakeStream(service)
        request(directory, """{"seconds": 10}""")
        val requestFile = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        deliverUntil(stream, directory) { !requestFile.exists() }
        repeat(20) { stream.deliverFrame(); Thread.sleep(1) }

        service.onCaptureStopped()

        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (sidecars(directory).isEmpty() && System.nanoTime() < deadline) Thread.sleep(5)
        val sidecar = JSONObject(sidecars(directory).single().readText())
        val count = sidecar.getInt("sample_count")
        assertEquals("stopped", sidecar.getString("stop_reason"))
        assertTrue("recorded $count samples", count in 1 until 10 * 16_000)
        val scores = sidecar.getJSONArray("scores")
        for (index in 0 until scores.length()) {
            assertTrue(scores.getJSONObject(index).getLong("end_sample") <= count)
        }
        assertEquals(count * 2L, File(directory, sidecar.getString("pcm_file")).length())
    }

    @Test
    fun anInvalidRequestIsReportedAndNothingIsRecorded() {
        val (service, directory) = newService()
        val stream = FakeWakeStream(service)
        request(directory, """{"seconds": 0}""")
        val error = File(directory, WakeStreamCaptureRequest.ERROR_FILE_NAME)

        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (!error.exists() && System.nanoTime() < deadline) {
            stream.deliverFrame()
            Thread.sleep(1)
        }
        service.onCaptureStopped()

        assertTrue(error.exists())
        assertTrue(JSONObject(error.readText()).getString("error").contains("seconds"))
        assertFalse(File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME).exists())
        assertTrue(sidecars(directory).isEmpty())
    }

    @Test
    fun theFilesAreWrittenOnlyAfterTheRecordingEnds() {
        val (service, directory) = newService()
        val stream = FakeWakeStream(service)
        request(directory, """{"seconds": 60}""")
        val requestFile = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        deliverUntil(stream, directory) { !requestFile.exists() }
        repeat(50) { stream.deliverFrame(); Thread.sleep(1) }

        // Frames were delivered while the recording was armed, yet no file exists yet.
        assertTrue(sidecars(directory).isEmpty())
        assertTrue(directory.listFiles { file -> file.name.endsWith(".pcm") }.orEmpty().isEmpty())
        service.onCaptureStopped()
    }

    @Test
    fun aTenSecondCaptureHoldsEveryStepEvenWhenTheEvaluatorLagsTheCapture() {
        val (service, directory) = newService()
        // The frame that fills the buffer is scored three frames later, after the recording has ended.
        val stream = FakeWakeStream(service, scoreLagFrames = 3)
        request(directory, """{"seconds": 10}""")

        deliverUntil(stream, directory) { sidecars(directory).isNotEmpty() }
        service.onCaptureStopped()

        val sidecar = JSONObject(sidecars(directory).single().readText())
        val scores = sidecar.getJSONArray("scores")
        assertEquals(10 * 16_000, sidecar.getInt("sample_count"))
        assertTrue(sidecar.getBoolean("scores_complete"))
        // 160,000 recorded samples contain exactly 125 step ends, the last within one step of the final sample.
        assertEquals(125, scores.length())
        val lastEnd = scores.getJSONObject(scores.length() - 1).getLong("end_sample")
        assertTrue("last step ends at $lastEnd", lastEnd in (10 * 16_000L - STEP_SAMPLES + 1)..(10 * 16_000L))
        for (index in 1 until scores.length()) {
            assertEquals(
                scores.getJSONObject(index - 1).getLong("end_sample") + STEP_SAMPLES,
                scores.getJSONObject(index).getLong("end_sample"),
            )
        }
    }

    @Test
    fun aRequestWaitingBeforeTheRecorderExistedStillYieldsTheRecorderAndEveryStepOfATenSecondCapture() {
        val recorderLive = AtomicBoolean(false)
        val (service, directory) = newService(recorderLive)
        val stream = FakeWakeStream(service, recorderLive, scoreLagFrames = 3)
        // The request is taken while the recorder does not exist yet, as at the start of a capture generation.
        request(directory, """{"seconds": 10}""")
        val requestFile = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        val deadline = System.nanoTime() + WAIT_MS * 1_000_000L
        while (requestFile.exists() && System.nanoTime() < deadline) Thread.sleep(1)
        Thread.sleep(100)
        assertFalse(recorderLive.get())

        deliverUntil(stream, directory) { sidecars(directory).isNotEmpty() }
        service.onCaptureStopped()

        val sidecar = JSONObject(sidecars(directory).single().readText())
        assertEquals(42, sidecar.getJSONObject("recorder_at_start").getInt("audio_session_id"))
        assertEquals(15, sidecar.getJSONObject("recorder_at_end").getJSONObject("routed_input_device").getInt("type"))
        // The recording starts at the stream start, so the 125 step ends are 1,280 apart up to the final sample.
        val scores = sidecar.getJSONArray("scores")
        assertEquals(0L, sidecar.getLong("first_sample_stream_index"))
        assertTrue(sidecar.getBoolean("scores_complete"))
        assertEquals(125, scores.length())
        assertEquals(10 * 16_000L, scores.getJSONObject(scores.length() - 1).getLong("end_sample"))
    }
}
