package io.github.tensorlord.rubato

/** Method-channel argument parsing and reply encoding of the PCM transport (wire schema version 1). */
internal object CommandPcmProtocol {
    data class OpenRequest(
        val purpose: PcmCapturePurpose,
        val trigger: CommandStartTrigger,
        val utteranceMaxMs: Long,
        /** The Dart lease generation that tags a command start; absent for an untagged start. */
        val captureGeneration: Long = CommandRouteLifecycle.NO_CAPTURE,
    )

    data class Acknowledgement(val purpose: PcmCapturePurpose, val generation: Long, val sequence: Long)

    private val purposes = mapOf("command" to PcmCapturePurpose.COMMAND, "wake" to PcmCapturePurpose.WAKE)
    private val triggers = mapOf(
        "explicit" to CommandStartTrigger.EXPLICIT,
        "automatic" to CommandStartTrigger.AUTOMATIC,
        "wake" to CommandStartTrigger.WAKE,
    )

    /** Null for any argument that is not exactly the documented shape. */
    fun parseOpen(arguments: Any?): OpenRequest? {
        val map = arguments as? Map<*, *> ?: return null
        if (map["schemaVersion"] != CommandPcmTransport.SCHEMA_VERSION) return null
        val purpose = purposes[map["purpose"]] ?: return null
        val trigger = triggers[map["trigger"]] ?: return null
        val cap = (map["utteranceMaxMs"] as? Number)?.toLong()?.takeIf { it > 0 } ?: return null
        val tag = map["captureGeneration"]
        if (tag != null && tag !is Number) return null
        val generation = (tag as? Number)?.toLong() ?: CommandRouteLifecycle.NO_CAPTURE
        return OpenRequest(purpose, trigger, cap, generation)
    }

    fun parseAcknowledgement(arguments: Any?): Acknowledgement? {
        val map = arguments as? Map<*, *> ?: return null
        val purpose = purposes[map["purpose"]] ?: return null
        val generation = (map["generation"] as? Number)?.toLong() ?: return null
        val sequence = (map["sequence"] as? Number)?.toLong() ?: return null
        return Acknowledgement(purpose, generation, sequence)
    }

    fun parseGeneration(arguments: Any?): Long? =
        ((arguments as? Map<*, *>)?.get("generation") as? Number)?.toLong()

    /**
     * The controller's wake intent at the end of its busy span; null when the call carries none (the lifecycle
     * keeps its current wake intent).
     */
    fun parseWakeWanted(arguments: Any?): Boolean? =
        (arguments as? Map<*, *>)?.get("wakeWanted") as? Boolean

    fun encode(reply: PcmOpenReply, configuration: PcmTransportConfiguration): Map<String, Any?> = when (reply) {
        is PcmOpenReply.Started -> mapOf(
            "status" to "started", "schemaVersion" to CommandPcmTransport.SCHEMA_VERSION,
            "purpose" to reply.purpose.wire, "generation" to reply.generation, "route" to reply.route,
            "phoneFallback" to reply.phoneFallback, "inputVerified" to reply.inputVerified,
            "batchSamples" to configuration.batchSamples, "maxOutstandingCredits" to configuration.maxOutstandingCredits,
        )
        PcmOpenReply.BuiltInPath -> mapOf("status" to "built_in_path")
        is PcmOpenReply.NotInUse -> notInUse(reply.reason)
        is PcmOpenReply.Unavailable -> mapOf("status" to "unavailable", "reason" to reply.reason)
    }

    /** The utterance cap of a `routing` query: the manifest is validated against it, as `open` does. */
    fun parseRoutingQuery(arguments: Any?): Long? =
        ((arguments as? Map<*, *>)?.get("utteranceMaxMs") as? Number)?.toLong()?.takeIf { it > 0 }

    /**
     * Whether a tagged command start reaches the route lifecycle (and so is answered by exactly one settlement),
     * or headset command capture is off and the ordinary recorder serves every capture.
     */
    fun routing(availability: CommandRouteAvailability): Map<String, Any?> = when (availability) {
        is CommandRouteAvailability.Available -> mapOf("inUse" to true)
        is CommandRouteAvailability.Unavailable ->
            mapOf("inUse" to false, "reason" to availability.reason.name.lowercase())
    }

    fun notInUse(reason: String): Map<String, Any?> = mapOf("status" to "not_in_use", "reason" to reason)
}
