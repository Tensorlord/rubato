package io.github.tensorlord.rubato

/** One snapshot only; IDs and optional addresses must not be persisted. */
internal data class CurrentScoDevice<T>(val device: T, val id: Int, val address: String?)

internal data class CurrentScoPair<T>(val sink: CurrentScoDevice<T>, val input: CurrentScoDevice<T>)

/** The caller filters the current communication sinks and current input devices to SCO. */
internal fun <T> uniqueCurrentScoPair(
    sinks: List<CurrentScoDevice<T>>,
    inputs: List<CurrentScoDevice<T>>,
): CurrentScoPair<T>? {
    val sink = sinks.singleOrNull() ?: return null
    val input = inputs.singleOrNull() ?: return null
    val sinkAddress = sink.address?.takeIf { it.isNotBlank() }
    val inputAddress = input.address?.takeIf { it.isNotBlank() }
    if (sinkAddress != null && inputAddress != null && sinkAddress != inputAddress) return null
    return CurrentScoPair(sink, input)
}
