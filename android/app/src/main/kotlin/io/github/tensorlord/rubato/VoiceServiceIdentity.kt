package io.github.tensorlord.rubato

/** Process-local identities prevent an old service's destruction from clearing a newer one. */
internal object VoiceServiceIdentity {
    private var nextIdentity = 0L
    @Volatile var current: Long? = null
        private set
    @Volatile var stoppedByUser: Boolean = false
        private set
    @Volatile var stopGeneration: Long = 0
        private set

    /** A planned stop was sent to the service and the service has not yet processed it. */
    @Volatile var plannedStopPending: Boolean = false
        private set

    /** An already running service satisfies a start only when no planned stop is on its way to it. */
    fun startIsAlreadySatisfied(running: Boolean): Boolean = running && !plannedStopPending

    @Synchronized
    fun markPlannedStop() {
        plannedStopPending = true
    }

    @Synchronized
    fun started(): Long {
        val identity = ++nextIdentity
        current = identity
        stoppedByUser = false
        plannedStopPending = false
        return identity
    }

    @Synchronized
    fun requestUserStop(identity: Long?): Boolean {
        if (identity != current) return false
        stoppedByUser = true
        stopGeneration++
        return true
    }

    @Synchronized
    fun resume(expectedStopGeneration: Long): Boolean {
        if (stopGeneration != expectedStopGeneration) return false
        stoppedByUser = false
        return true
    }

    @Synchronized
    fun stop(identity: Long, userInitiated: Boolean): Boolean {
        if (current != identity) return false
        if (userInitiated) stoppedByUser = true
        current = null
        plannedStopPending = false
        return true
    }
}
