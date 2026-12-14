package io.github.tensorlord.rubato

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PcmCreditLedgerTest {
    // Synthetic contract examples; byte charges include all copies represented by a slot.
    private val charge = 60L

    @Test
    fun retired_delivery_occupies_global_budget_until_its_own_acknowledgement() {
        val commandGeneration = 1L
        val wakeGeneration = 2L
        val ledger = PcmCreditLedger(2, 2 * charge)
        ledger.begin(PcmCapturePurpose.COMMAND, commandGeneration)
        val old = requireNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, commandGeneration, charge))
        ledger.retire(PcmCapturePurpose.COMMAND, commandGeneration)
        ledger.begin(PcmCapturePurpose.WAKE, wakeGeneration)
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
        val fresh = requireNotNull(ledger.reserve(PcmCapturePurpose.WAKE, wakeGeneration, charge))
        assertNull(ledger.reserve(PcmCapturePurpose.WAKE, wakeGeneration, charge))
        assertTrue(ledger.settle(old))
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
        assertFalse(ledger.settle(old))
        assertTrue(ledger.settle(fresh))
        assertEquals(PcmCreditOccupancy(0, 0), ledger.occupancy())
    }

    @Test
    fun duplicate_acknowledgements_do_not_settle_another_slot() {
        val generation = 4L
        val ledger = PcmCreditLedger(2, 2 * charge)
        ledger.begin(PcmCapturePurpose.COMMAND, generation)
        val first = requireNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        val second = requireNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        assertTrue(ledger.settle(first))
        assertFalse(ledger.settle(first))
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
        assertTrue(ledger.settle(second))
        assertEquals(PcmCreditOccupancy(0, 0), ledger.occupancy())
    }

    @Test
    fun wrong_purpose_and_retired_capture_cannot_reserve_or_settle() {
        val generation = 5L
        val ledger = PcmCreditLedger(2, 2 * charge)
        ledger.begin(PcmCapturePurpose.COMMAND, generation)
        val id = requireNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        assertFalse(ledger.settle(id.copy(purpose = PcmCapturePurpose.WAKE)))
        ledger.retire(PcmCapturePurpose.COMMAND, generation)
        assertNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
    }

    @Test
    fun retired_generation_cannot_be_reused_while_its_acknowledgement_is_pending() {
        val generation = 9L
        val ledger = PcmCreditLedger(2, 2 * charge)
        ledger.begin(PcmCapturePurpose.COMMAND, generation)
        requireNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        ledger.retire(PcmCapturePurpose.COMMAND, generation)
        val result = runCatching { ledger.begin(PcmCapturePurpose.COMMAND, generation) }
        assertTrue(result.exceptionOrNull() is IllegalArgumentException)
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
    }

    @Test
    fun byte_limit_is_checked_without_overflow() {
        val generation = 7L
        val ledger = PcmCreditLedger(2, charge)
        ledger.begin(PcmCapturePurpose.COMMAND, generation)
        assertNotNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge))
        assertNull(ledger.reserve(PcmCapturePurpose.COMMAND, generation, Long.MAX_VALUE))
        assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
    }

    @Test
    fun concurrent_reservations_cannot_exceed_global_credit_limit() {
        val generation = 8L
        val ledger = PcmCreditLedger(1, charge)
        ledger.begin(PcmCapturePurpose.COMMAND, generation)
        val start = CountDownLatch(1)
        val ready = CountDownLatch(2)
        val executor = Executors.newFixedThreadPool(2)
        try {
            val attempts = (0 until 2).map {
                executor.submit<PcmCreditId?> {
                    ready.countDown()
                    start.await()
                    ledger.reserve(PcmCapturePurpose.COMMAND, generation, charge)
                }
            }
            assertTrue(ready.await(5, TimeUnit.SECONDS))
            start.countDown()
            assertEquals(1, attempts.count { it.get(5, TimeUnit.SECONDS) != null })
            assertEquals(PcmCreditOccupancy(1, charge), ledger.occupancy())
        } finally {
            start.countDown()
            executor.shutdownNow()
            assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS))
        }
    }
}
