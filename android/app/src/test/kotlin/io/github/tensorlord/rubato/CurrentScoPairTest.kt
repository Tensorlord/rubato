package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Test

class CurrentScoPairTest {
    @Test
    fun pairs_only_unique_current_candidates_with_consistent_available_addresses() {
        val rows = javaClass.getResourceAsStream("/current_sco_pair_cases.yaml")!!
            .bufferedReader().readLines().filter { it.isNotBlank() && !it.startsWith("#") }
        fun devices(field: String): List<CurrentScoDevice<Unit>> =
            if (field == "-") emptyList() else field.split(",").map { item ->
                val parts = item.split("@")
                CurrentScoDevice(Unit, parts[0].toInt(), parts[1].takeUnless { it == "-" })
            }
        rows.forEach { row ->
            val name = row.substringBefore(":").trim()
            val fields = row.substringAfter(":").trim().split("|")
            val pair = uniqueCurrentScoPair(devices(fields[0]), devices(fields[1]))
            assertEquals(name, fields[2].toIntOrNull(), pair?.sink?.id)
            assertEquals(name, fields[3].toIntOrNull(), pair?.input?.id)
        }
    }
}
