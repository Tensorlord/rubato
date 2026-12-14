package io.github.tensorlord.rubato

/** Identifies a single reservation, including its capture purpose and generation. */
internal data class PcmCreditId(val purpose: PcmCapturePurpose, val generation: Long, val sequence: Long)

internal enum class PcmCapturePurpose { COMMAND, WAKE }

/**
 * Accounts for transport reservations across live and retired captures. A reservation's
 * byte charge must include every retained copy that its owner will allocate. Retiring a
 * generation fences new reservations but does not settle its outstanding deliveries.
 * This primitive does not itself account for recorder or utterance buffers.
 */
internal class PcmCreditLedger(private val maxCredits: Int, private val maxBytes: Long) {
    init {
        require(maxCredits > 0 && maxBytes > 0)
    }

    private data class Generation(val purpose: PcmCapturePurpose, val number: Long)
    private val outstanding = mutableMapOf<PcmCreditId, Long>()
    private var active: Generation? = null
    private var lastGeneration = -1L
    private var nextSequence = 0L
    private var bytes = 0L

    @Synchronized
    fun begin(purpose: PcmCapturePurpose, generation: Long) {
        require(active == null && generation > lastGeneration) { "capture generation must advance after retirement" }
        active = Generation(purpose, generation)
        lastGeneration = generation
        nextSequence = 0
    }

    /** Returns null on exhaustion or after retirement, before any allocation or posting. */
    @Synchronized
    fun reserve(purpose: PcmCapturePurpose, generation: Long, retainedBytes: Long): PcmCreditId? {
        require(retainedBytes > 0)
        if (active != Generation(purpose, generation)) return null
        if (outstanding.size >= maxCredits || retainedBytes > maxBytes - bytes) return null
        check(nextSequence < Long.MAX_VALUE) { "PCM sequence exhausted" }
        val id = PcmCreditId(purpose, generation, nextSequence++)
        outstanding[id] = retainedBytes
        bytes += retainedBytes
        return id
    }

    @Synchronized
    fun retire(purpose: PcmCapturePurpose, generation: Long) {
        if (active == Generation(purpose, generation)) active = null
    }

    /** Only a reservation that is actually outstanding can return a credit. */
    @Synchronized
    fun settle(id: PcmCreditId): Boolean {
        val released = outstanding.remove(id) ?: return false
        bytes -= released
        return true
    }

    /**
     * Settles every outstanding reservation because the consumer is gone and nothing
     * can acknowledge them. Disposal is a confirmed drain, so the budget is freed.
     */
    @Synchronized
    fun settleAll(): Int {
        val count = outstanding.size
        outstanding.clear()
        bytes = 0
        return count
    }

    @Synchronized
    fun occupancy(): PcmCreditOccupancy = PcmCreditOccupancy(outstanding.size, bytes)
}

internal data class PcmCreditOccupancy(val credits: Int, val bytes: Long)
