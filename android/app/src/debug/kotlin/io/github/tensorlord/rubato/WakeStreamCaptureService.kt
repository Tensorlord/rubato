package io.github.tensorlord.rubato

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.security.DigestOutputStream
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicReference

/**
 * Debug-only recorder of the exact samples handed to the wake frontend.
 *
 * Threads: the audio capture thread calls [onFrame] and the evaluation thread
 * calls [onFrameScored]; both only copy into buffers allocated when a request
 * is accepted. One daemon thread per capture generation watches the request
 * file, waits for the session to finish and writes the files, so no file access
 * and no blocking happens on either audio-path thread.
 */
internal class WakeStreamCaptureService(
    private val directory: File,
    private val wallClockMs: () -> Long = System::currentTimeMillis,
    private val pollIntervalMs: Long = POLL_INTERVAL_MS,
    private val scoreDrainTimeoutMs: Long = SCORE_DRAIN_TIMEOUT_MS,
) {
    private class GenerationState(
        val generation: Long,
        @Volatile var describeRecorder: () -> Map<String, Any?>?,
    ) {
        /** Samples delivered to the wake frontend so far; written by the capture thread only. */
        var deliveredSamples = 0L

        /** Samples the detector has scored so far; written by the evaluation thread only. */
        var scoredSamples = 0L

        @Volatile
        var stopped = false

        val session = AtomicReference<WakeStreamCaptureSession?>(null)
    }

    private val current = AtomicReference<GenerationState?>(null)

    fun onCaptureStarted(generation: Long, describeRecorder: () -> Map<String, Any?>?) {
        val state = stateFor(generation)
        state.describeRecorder = describeRecorder
        Thread({ watchRequests(state) }, WATCHER_THREAD_NAME).apply {
            isDaemon = true
            start()
        }
    }

    /** Capture thread. */
    fun onFrame(generation: Long, samples: ShortArray, captureStartUs: Long) {
        val state = stateFor(generation)
        state.session.get()?.appendFrame(state.deliveredSamples, samples, captureStartUs)
        state.deliveredSamples += samples.size
    }

    /**
     * Evaluation thread; called once per frame after the detector consumed it. Returns the records to
     * hand to the app: a wake that belongs to a capture is withheld from it, because on a wake the app
     * records a command, which stops wake listening and with it the capture.
     */
    fun onFrameScored(
        generation: Long,
        frameSamples: Int,
        pendingSamples: Int,
        records: List<ScoreRecord>,
    ): List<ScoreRecord> {
        val state = stateFor(generation)
        val frameStart = state.scoredSamples
        state.scoredSamples += frameSamples
        val session = state.session.get() ?: return records
        session.recordScoredFrame(state.scoredSamples, pendingSamples, records)
        return if (session.coversFrameAt(frameStart)) records.map { it.copy(wake = false) } else records
    }

    fun onCaptureStopped() {
        val state = current.get() ?: return
        state.stopped = true
        state.session.get()?.finish(WakeStreamStopReason.STOPPED)
    }

    private fun stateFor(generation: Long): GenerationState {
        while (true) {
            val existing = current.get()
            if (existing != null && existing.generation == generation) return existing
            val created = GenerationState(generation) { null }
            if (current.compareAndSet(existing, created)) {
                existing?.let {
                    it.stopped = true
                    it.session.get()?.finish(WakeStreamStopReason.STOPPED)
                }
                return created
            }
        }
    }

    private fun watchRequests(state: GenerationState) {
        try {
            directory.mkdirs()
            while (!state.stopped && current.get() === state) {
                val request = takeRequest()
                if (request == null) {
                    Thread.sleep(pollIntervalMs)
                } else {
                    record(state, request)
                }
            }
        } catch (_: InterruptedException) {
            // The process is going down; nothing is left to write.
        }
    }

    /** Consumes the request file: a valid request is returned, an invalid one is reported in the error file. */
    private fun takeRequest(): WakeStreamCaptureRequest? {
        val file = File(directory, WakeStreamCaptureRequest.REQUEST_FILE_NAME)
        if (!file.exists()) return null
        val text = try {
            file.readText()
        } catch (_: IOException) {
            return null
        } finally {
            file.delete()
        }
        return try {
            WakeStreamCaptureRequest.parse(text)
        } catch (error: IllegalArgumentException) {
            writeRequestError(error.message ?: "invalid request")
            null
        }
    }

    private fun record(state: GenerationState, request: WakeStreamCaptureRequest) {
        File(directory, WakeStreamCaptureRequest.ERROR_FILE_NAME).delete()
        val session = WakeStreamCaptureSession(
            request,
            state.generation,
            wallClockMs,
        )
        state.session.set(session)
        // A stop that won before the session was visible must still end it.
        if (state.stopped) session.finish(WakeStreamStopReason.STOPPED)
        // The recorder exists only once the capture thread delivers audio; a request that was waiting
        // when the generation started is taken before that.
        if (session.awaitFirstSampleOrEnd()) session.noteRecorderAtStart(describe(state) ?: emptyMap())
        session.await()
        if (session.buffer.size == 0) {
            state.session.compareAndSet(session, null)
            writeRequestError("capture stopped before any audio was delivered")
            return
        }
        // The session stays attached while the evaluation thread scores the frame that filled the
        // buffer; that frame arrives after the capture thread finished the session.
        val scoresComplete = session.awaitScoresThroughCapturedSamples(scoreDrainTimeoutMs)
        state.session.compareAndSet(session, null)
        try {
            write(session, scoresComplete, describe(state))
        } catch (error: IOException) {
            writeRequestError("writing the recording failed: ${error.message}")
        }
    }

    private fun describe(state: GenerationState): Map<String, Any?>? = try {
        state.describeRecorder()
    } catch (_: Exception) {
        // The recorder may already be released when a capture ends, and
        // AudioRecord.getActiveMicrophones declares an IOException.
        null
    }

    private fun write(session: WakeStreamCaptureSession, scoresComplete: Boolean, recorderAtEnd: Map<String, Any?>?) {
        val stem = "wake-stream-" +
            WakeStreamCaptureSidecar.utcFileStamp(session.startWallClockMs) +
            "-g${session.generation}"
        val pcm = File(directory, "$stem.pcm")
        val digest = MessageDigest.getInstance("SHA-256")
        writeAtomically(pcm) { out ->
            session.buffer.writeTo(DigestOutputStream(out, digest))
        }
        val outcome = WakeStreamCaptureOutcome(
            pcm.name,
            digest.digest().joinToString("") { "%02x".format(it) },
            scoresComplete,
            recorderAtEnd,
        )
        // The sidecar is written last: its presence marks a complete recording.
        writeAtomically(File(directory, "$stem.json")) { out ->
            out.write(WakeStreamCaptureSidecar.toJson(session, outcome).toString(2).toByteArray())
        }
    }

    private fun writeRequestError(message: String) {
        val text = org.json.JSONObject().put("error", message).toString()
        try {
            writeAtomically(File(directory, WakeStreamCaptureRequest.ERROR_FILE_NAME)) {
                it.write(text.toByteArray())
            }
        } catch (_: IOException) {
            // Nowhere left to report to.
        }
    }

    private fun writeAtomically(target: File, body: (OutputStream) -> Unit) {
        val partial = File(directory, target.name + PARTIAL_SUFFIX)
        try {
            FileOutputStream(partial).use(body)
            if (!partial.renameTo(target)) throw IOException("could not rename ${partial.name}")
        } finally {
            partial.delete()
        }
    }

    companion object {
        const val POLL_INTERVAL_MS = 250L
        const val SCORE_DRAIN_TIMEOUT_MS = 3_000L
        private const val WATCHER_THREAD_NAME = "wake-stream-capture"
        private const val PARTIAL_SUFFIX = ".partial"
    }
}
