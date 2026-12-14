package io.github.tensorlord.rubato

/** The requested physical input, independent of the client PCM format. */
internal enum class CaptureInputKind { BUILT_IN, BLUETOOTH_SCO }

internal enum class InputKindVerification { VERIFIED, MISMATCH, UNVERIFIABLE }

internal data class CaptureInputDevice(val id: Int, val type: Int)

internal fun <T> selectBuiltInInput(devices: List<T>, address: String, type: (T) -> Int, deviceAddress: (T) -> String): T? =
    devices.filter { type(it) == android.media.AudioDeviceInfo.TYPE_BUILTIN_MIC && deviceAddress(it) == address }.singleOrNull()

/** Checks a recorder's observed input against the input selected for it. */
internal fun interface CaptureInputKindVerifier {
    fun verify(
        requested: CaptureInputKind,
        requestedDeviceId: Int?,
        observation: CaptureRecordingSnapshot,
    ): InputKindVerification
}

internal class PlatformCaptureInputKindVerifier : CaptureInputKindVerifier {
    override fun verify(
        requested: CaptureInputKind,
        requestedDeviceId: Int?,
        observation: CaptureRecordingSnapshot,
    ): InputKindVerification {
        val observed = observation.input
        if (observed == null) return InputKindVerification.UNVERIFIABLE
        if (requested == CaptureInputKind.BUILT_IN) {
            if (observed.type != android.media.AudioDeviceInfo.TYPE_BUILTIN_MIC) return InputKindVerification.MISMATCH
            val selectedId = observation.selectedBuiltInDeviceId ?: return InputKindVerification.UNVERIFIABLE
            return if (observed.id == selectedId) InputKindVerification.VERIFIED else InputKindVerification.MISMATCH
        }
        return if (observed.type == android.media.AudioDeviceInfo.TYPE_BLUETOOTH_SCO &&
            requestedDeviceId != null && observed.id == requestedDeviceId
        ) {
            InputKindVerification.VERIFIED
        } else {
            InputKindVerification.MISMATCH
        }
    }
}

internal data class CapturePcmFormat(val sampleRate: Int, val channelCount: Int, val encoding: Int)

/** Client format and hardware format are separate: Android may convert between them. */
internal data class CaptureRecordingSnapshot(
    val input: CaptureInputDevice?,
    val clientFormat: CapturePcmFormat?,
    val deviceFormat: CapturePcmFormat?,
    val silenced: Boolean?,
    val silencingObservable: Boolean = true,
    val platformRecorder: android.media.AudioRecord? = null,
    val platformContext: android.content.Context? = null,
    val selectedBuiltInDeviceId: Int? = null,
)

/** Only bounded input metadata crosses the native metrics boundary. */
internal fun captureRouteMetadata(
    route: OpenWakeWordSelectedRoute?,
    verification: InputKindVerification?,
): Map<String, Any?> = mapOf(
    "inputKindVerification" to if (verification == InputKindVerification.VERIFIED) "verified" else "unverified",
) + (route?.let {
    mapOf(
        "currentRouteType" to it.kind,
        "currentRouteDeviceId" to it.device.id,
        "currentRouteSampleRate" to it.sampleRate,
        "routeValidated" to (verification == InputKindVerification.VERIFIED),
    )
} ?: emptyMap())

internal enum class CaptureAdmission { WAIT, VERIFIED, UNVERIFIED, WRONG_INPUT, WRONG_FORMAT, SILENCED }

internal class CaptureAdmissionVerifier(
    private val inputVerifier: CaptureInputKindVerifier,
    private val requested: CaptureInputKind,
    private val requestedDeviceId: Int?,
    private val expectedClientFormat: CapturePcmFormat,
) {
    fun assess(snapshot: CaptureRecordingSnapshot): CaptureAdmission {
        val input = inputVerifier.verify(requested, requestedDeviceId, snapshot)
        if (input == InputKindVerification.MISMATCH) return CaptureAdmission.WRONG_INPUT
        if (snapshot.clientFormat == null) return CaptureAdmission.WAIT
        if (snapshot.clientFormat != expectedClientFormat) return CaptureAdmission.WRONG_FORMAT
        if (snapshot.silenced == null) {
            return if (requested == CaptureInputKind.BUILT_IN && !snapshot.silencingObservable) {
                CaptureAdmission.UNVERIFIED
            } else CaptureAdmission.WAIT
        }
        if (snapshot.silenced) return CaptureAdmission.SILENCED
        return when (input) {
            InputKindVerification.VERIFIED -> CaptureAdmission.VERIFIED
            InputKindVerification.MISMATCH -> CaptureAdmission.WRONG_INPUT
            InputKindVerification.UNVERIFIABLE ->
                if (requested == CaptureInputKind.BUILT_IN) CaptureAdmission.UNVERIFIED else CaptureAdmission.WAIT
        }
    }
}

/** Bounded readiness: SCO can move from a transient input to its requested device. */
internal class CaptureReadiness(
    private val verifier: CaptureAdmissionVerifier,
    private val requested: CaptureInputKind,
    private val deadlineMs: Long,
    private val recheckMs: Long,
    private val clockMs: () -> Long,
) {
    fun await(
        active: () -> Boolean,
        snapshot: () -> CaptureRecordingSnapshot,
        waitForChange: (Long) -> Unit,
    ): CaptureAdmission? {
        val start = clockMs()
        while (active()) {
            val admission = verifier.assess(snapshot())
            when (admission) {
                CaptureAdmission.VERIFIED, CaptureAdmission.UNVERIFIED,
                CaptureAdmission.WRONG_FORMAT, CaptureAdmission.SILENCED -> return admission
                CaptureAdmission.WRONG_INPUT -> if (requested == CaptureInputKind.BUILT_IN) return admission
                CaptureAdmission.WAIT -> Unit
            }
            val remaining = deadlineMs - (clockMs() - start)
            if (remaining <= 0) return admission
            waitForChange(minOf(remaining, recheckMs))
        }
        return null
    }
}

/** Serializes callback publication with the last snapshot and batch admission. */
internal class CaptureRevisionBarrier {
    private val lock = java.lang.Object()
    private var revision = 0L

    fun changed() = synchronized(lock) { revision++; lock.notifyAll() }
    fun revision(): Long = synchronized(lock) { revision }
    fun waitForChange(maxWaitMs: Long) = synchronized(lock) {
        if (maxWaitMs > 0) lock.wait(maxWaitMs)
    }

    fun submitIfStable(
        expectedRevision: Long,
        expected: CaptureRecordingSnapshot,
        snapshot: () -> CaptureRecordingSnapshot,
        submit: () -> Boolean,
    ): Boolean? = synchronized(lock) {
        if (revision != expectedRevision || snapshot() != expected) null else submit()
    }
}

internal data class CaptureReadTicket(val revision: Long, val snapshot: CaptureRecordingSnapshot)
internal enum class CaptureBatchDecision { DISCARD, ADMIT_VERIFIED, ADMIT_UNVERIFIED, REJECT_INPUT, REJECT_FORMAT, REJECT_SILENCED }

/** A batch spanning a route/configuration transition never reaches inference. */
internal class CaptureBatchGate(private val verifier: CaptureAdmissionVerifier) {
    private var discardNext = true

    fun discardAfterTransition() { discardNext = true }

    fun finish(ticket: CaptureReadTicket, revision: Long, snapshot: CaptureRecordingSnapshot): CaptureBatchDecision {
        if (ticket.revision != revision || ticket.snapshot != snapshot) {
            discardNext = true
            return CaptureBatchDecision.DISCARD
        }
        return when (verifier.assess(snapshot)) {
            CaptureAdmission.WAIT -> { discardNext = true; CaptureBatchDecision.DISCARD }
            CaptureAdmission.WRONG_INPUT -> CaptureBatchDecision.REJECT_INPUT
            CaptureAdmission.WRONG_FORMAT -> CaptureBatchDecision.REJECT_FORMAT
            CaptureAdmission.SILENCED -> CaptureBatchDecision.REJECT_SILENCED
            CaptureAdmission.VERIFIED, CaptureAdmission.UNVERIFIED -> {
                if (discardNext) {
                    discardNext = false
                    CaptureBatchDecision.DISCARD
                } else if (verifier.assess(snapshot) == CaptureAdmission.VERIFIED) {
                    CaptureBatchDecision.ADMIT_VERIFIED
                } else CaptureBatchDecision.ADMIT_UNVERIFIED
            }
        }
    }
}
